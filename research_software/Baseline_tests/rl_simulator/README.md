# Step 4 - simulatore di qualità (prototipo diagnostico)

Questo è un **primo ambiente Gymnasium**, non il simulatore finale per PPO.
La logica è in `quality_env.py`; il notebook `01_quality_routing_environment.ipynb`
spiega ogni fase e mostra una timeline. `test_quality_env.py` verifica causalità
e casi di risposta tardiva anche senza installare Gymnasium. Il notebook
include inoltre un audit della copertura GT, degli intervalli fra frame
annotati e prove sintetiche di leakage, HOLD_REMOTE, reward differita e
risposta obsoleta. Queste verifiche non equivalgono a validare la policy.

## Modalità operativa consigliata

Per sviluppo e test: ambiente virtuale **WSL**, con repository letto da `/mnt/c/`.
Non servono Motorola, VPN, PNG o video durante gli episodi: il modulo carica
soltanto `frames.csv`, ground truth CSV, i due JSONL e gli ZIP delle analisi
baseline. Con l'SSD limitato, non duplicare i video. Colab è un'alternativa
per training più pesante, ma richiede caricare e versionare il piccolo bundle
di CSV/JSONL/profili (non i video) su Drive; non assumere che il path Windows
sia disponibile in Colab.

Da WSL, entra prima nella root del progetto (il prompt non deve più mostrare `~`):

```bash
cd /mnt/c/Users/matti/Desktop/PoliTo/ICT4SS/Secondo_anno/Thesis/Adaptive_offloading_PPE_detection_5G
test -f Baseline_tests/rl_simulator/quality_env.py && pwd
python3 -m venv ~/venvs/ppe-rl
source ~/venvs/ppe-rl/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy gymnasium jupyterlab
python -m unittest discover -s Baseline_tests/rl_simulator -p 'test_*.py' -v
jupyter lab Baseline_tests/rl_simulator/01_quality_routing_environment.ipynb
```

Se WSL non è accessibile sul tuo laptop, le stesse dipendenze possono essere
installate in un venv Python su Windows; non serve Colab per il pilot. Non
installiamo ancora Stable-Baselines3: prima si valida l'ambiente.

## Contratto e limiti dichiarati

- Un episodio è un video annotato, con timestamp di origine in `frames.csv`.
- La prima inferenza locale è forzata e non retribuita. Dalle successive scelte
  `LOCAL=0`, `REMOTE=1`; il prezzo remoto viene pagato una volta per richiesta
  effettivamente completata, inclusi errori/scarti. `HOLD_REMOTE` non invia.
- I completamenti vengono programmati con durate campionate dalle baseline
  corrispondenti. La distribuzione degli errori è empirica, ma il campionamento
  indipendente non riproduce burst, correlazioni radio o condizioni termiche.
- Le detection di un frame entrano nell'osservazione solo dopo il suo evento di
  completamento e, se più vecchie della fonte pubblicata, sono scartate.
- La reward usa macro-F1 class-wise a IoU 0.5, più `-lambda` per richiesta
  remota. Ground truth e predizioni controfattuali restano interne all'ambiente.
- Il vettore di 22 feature è **solo pilota**: persona principale, confidenze,
  conteggi e aree PPE, età/sorgente della detection e stato operativo. Non
  incorpora ancora tracker multipersona, varianza/presence rate, maschere di
  mancanza complete o associazione person-PPE identica all'app.
- Il supporto locale durante una richiesta remota non è ancora elaborazione
  concorrente: resta visibile l'ultimo risultato locale. La macchina a stati
  approvata nello step 3 richiede un handover più preciso prima del training.
- L'ultimo passo drena gli eventi già avviati. I frame non annotati non ricevono
  reward inventate. Questi campioni sono circa 1 Hz, **non 30 FPS**.
- La validazione è sul train; per calibrazione usare il val. I video test non
  sono letti da questo notebook.

## Verifiche eseguite

Il core è stato provato con `unittest` e con 87 frame reali del video
`morning_B_allPPE_outbound` più profili misurati di NPU e WiFi remoto.
L'utente ha eseguito `check_env` nel kernel PPE RL (WSL) il 12 novembre 2026:
shape `(22,)`, primo frame LOCAL forzato, nessuna eccezione. Le nuove celle
diagnostiche sono state eseguite nell'interprete locale senza Gymnasium;
eseguirle anche nel kernel WSL per il controllo finale. Non interpretare il
passaggio dei test come approvazione del modello temporale o della reward
per addestramento.

## Primo addestramento pilota (step 5)

`02_first_recurrent_ppo_pilot.ipynb` usa due episodi train completi:
`morning_B_allPPE_outbound` (87 frame) e `morning_A_noVest` (84 frame).
La sola validation è `afternoon_A_allPPE_outbound` (54 frame); i video test
restano esclusi. `pilot_training.py` alterna gli episodi e produce un replay
per controller senza rimescolare i frame. Il notebook confronta la policy
RecurrentPPO/LSTM con `always_local` e `always_remote`, poi salva checkpoint,
timeline e hash degli input sotto `runs/`.

Per il kernel WSL `ppe-rl` usare PyTorch CPU-only e le versioni di SB3 fissate
nelle istruzioni iniziali del notebook. Con spazio disco limitato, installare
con `--no-cache-dir` e senza gli extra di SB3. Qui non possiamo avviare WSL
dal processo Codex (accesso negato): sintassi delle celle e allineamento dei
tre episodi sono stati verificati localmente, ma il fit PyTorch deve essere
eseguito e controllato nel kernel PPE RL (WSL) dell'utente.

Questo pilot non è ancora una policy deployable: 171 frame train, decisioni
~1 Hz, reward e prezzo provvisori, handover ausiliario assente e un solo video
validation. Le ripetizioni del fit non aumentano la diversità del dataset.

Il primo fit (4.096 timesteps, 13 novembre 2026) è salvato in
`runs/pilot_20261113_095641/`. Sul validation ha replicato `always_remote`
senza transizioni: reward 45,717 contro 43,458 di `always_local`.
`03_pilot_diagnostics.ipynb` ricarica quel checkpoint senza modificarlo,
misura P(REMOTE) dalla distribuzione dell'actor e calibra **solo sul train**
una soglia causale sull'area della persona per un confronto interpretabile.
L'esito della diagnostica non è ancora stato verificato nel kernel WSL.

Il notebook 02 è stato esteso per una seconda run indipendente da 32.768
timesteps con iperparametri invariati. Prima del fit stampa il vantaggio netto
remoto sui soli train; il logger SB3 scrive `progress.csv`, il checkpoint viene
salvato subito dopo il fit, e due figure (`training_curves.png`,
`validation_timeline.png`) mostrano learning metrics, scelte, area osservata,
vantaggio controfattuale, costo e reward accumulati. Richiede `matplotlib`
nel venv. La vecchia run `pilot_20261113_095641` non viene sovrascritta.

La prossima versione del notebook 02 richiede `quality_frames_expanded_v1/`
con `frames.csv`, `ground_truth_boxes.csv`, `local_npu_expanded.jsonl` e
`remote_yolo26n960_expanded.jsonl`. Contiene i cinque video train annotati
ancora inutilizzati e `afternoon_A_allPPE_return` di validation. Finché
estrazione e runner non sono completati, il notebook si ferma prima del fit
con un elenco dei file mancanti; non ricade silenziosamente nel vecchio split.

## Prova minimum dwell simmetrico (16 novembre 2026)

`multiseed_real.py` avvia una nuova prova sui sette video train e due video
validation con `--dwell-ms 2000` (valore predefinito), prezzo remoto 0.07 e
nessuna penalità di switching. Il vincolo è misurato sui timestamp dei frame,
non sul numero di decisioni: una richiesta di cambio prima della scadenza
mantiene il percorso effettivo. La prima inferenza LOCAL forzata non avvia il
timer; ogni cambio *effettivo* sì. Un fallimento remoto consente il ritorno
immediato al LOCAL. Un timeout remoto resta fuori dal modello pilota.

Con dwell attivo l'osservazione ha 23 componenti: la nuova ultima componente
è il tempo residuo del blocco in secondi. I checkpoint precedenti a 22 feature
non sono compatibili e non vanno caricati come se fossero addestrati con dwell.
I CSV di validation distinguono `requested`, `effective`, `dwell_blocked` e
`dwell_remaining_ms_before`; grafici e conteggi delle transizioni usano il
percorso effettivo. Con `--dwell-feature auto` (predefinito), `--dwell-ms 0`
mantiene l'osservazione a 22 feature per gli esperimenti precedenti. Il
vincolo non è ancora integrato nell'app Android.

Da WSL, con `ppe-rl` attivo, eseguire dalla cartella `Baseline_tests/rl_simulator`:

```bash
python multiseed_real.py --dwell-ms 2000
```

Per ispezionare senza riaddestrare le probabilità delle policy salvate:

```bash
python audit_policy_probabilities.py runs/multiseed_dwell_20261116_102149 --seeds 10 20 50
```

Lo script produce CSV frame-per-frame e grafici sotto `probability_audit/`.
La qualità locale/remota e il vantaggio netto sono confronti retrospettivi
basati sul GT e non entrano negli input dell'agente. Si può passare come
argomento anche una precedente run senza dwell, per un confronto descrittivo.

Per verificare la sensibilità alle singole feature operative **senza
riaddestrare** e mantenendo fisso lo stato LSTM a ogni tick:

```bash
python audit_operational_features.py runs/multiseed_dwell_20261116_102149 --seeds 10 20 50
```

CSV, grafici e analisi sono sotto `operational_ablation/`. Le osservazioni
perturbate possono essere fuori distribuzione: sono diagnostiche locali, non
una stima dell'effetto di rimuovere una feature durante il training.

Il confronto fattoriale del 16 novembre 2026 è riassunto in
`FACTORIAL_DWELL_OBSERVATION_20261116.md`. Le due celle mancanti sono state
ottenute con:

```bash
python multiseed_real.py --dwell-ms 0 --dwell-feature on
python multiseed_real.py --dwell-ms 2000 --dwell-feature off
```

In queste condizioni scheduler e dimensione dell'osservazione sono separati
intenzionalmente. La condizione 23f/0ms aggiunge solo uno zero costante, non
una nuova informazione temporale.

Il replay esplorativo dell'isteresi probabilistica sullo scheduler (checkpoint
22f/0ms congelati) è in `runs/hysteresis_20261116_143100/analysis.md`.
`evaluate_hysteresis.py` confronta bande 0, 0.02, 0.05 e 0.10 su train e
validation, alimentando il simulatore con l'azione effettiva dello scheduler.
Non ha prodotto un miglioramento robusto: lo smoothing resta disattivato e
non è stato integrato nell'app Android.

## Sweep qualità–quota offload (16 novembre 2026)

Il protocollo prefissato è in `PARETO_PROTOCOL_20261116.md`. Gli script
`multiseed_real.py --dwell-ms 0 --dwell-feature off --price <valore>`
addestrano cinque seed indipendenti per prezzo sui sette train e valutano sui
due video validation. `evaluate_area_rule_pareto.py` calibra la regola
`person_area` solo sui train. `analyze_price_pareto.py` produce la figura e
il CSV della curva qualità grezza contro quota di richieste remote, mostrando
anche la dispersione dei seed e le baseline statiche. Le repliche di latenza
non sono campioni video indipendenti. I video test restano sigillati.
L'esito completo, inclusi i casi di chattering e collasso tra seed, è in
`PARETO_RESULTS_20261116.md`; la figura finale è
`runs/pareto_quality_offload_20261116.png`.

## Primo replay camera ~30 FPS del candidato (17 novembre 2026)

`replay_30fps_candidate.py` ricarica `PRICE=0.07 / seed=10`, verifica la
traccia di azioni 1 Hz e usa i PTS reali dei due video validation per il
solo replay temporale dello scheduler. Confronta ammissione sui soli tick
decisionali e ammissione quando il backend scelto è libero. Non genera
detection o reward sui frame intermedi e non usa i video test. Risultati,
limiti e interpretazione sono in `REPLAY30FPS_SEED10_20261117.md` e negli
artefatti `runs/replay30fps_seed10_20261117_verified/`.

## Ambiente 30 FPS con reward sui box visibili (18 novembre 2026)

`hybrid_quality_env.py` è il nuovo ambiente Gymnasium per la prossima
iterazione di training. **Non è ancora stato eseguito alcun fit con esso.**
`HybridQualityEnv` gestisce un video; `HybridEpisodePoolEnv` alterna video
train interi a ogni reset non-seeded, mantenendo il reset dello stato LSTM
solo ai confini dell'episodio.
L'azione resta binaria (`LOCAL=0`, `REMOTE=1`) e viene scelta solo ai frame
annotati (~1 Hz); tutti i PTS della camera avanzano lo scheduler a ~30 FPS.
La modalità resta fissa fino alla decisione successiva. Si ammette l'ultimo
frame camera disponibile quando il backend scelto è libero, senza coda e con
massimo un lavoro in volo per backend. La prima inferenza è LOCAL forzata.

La formula rimane macro-F1 delle quattro classi a IoU 0.5 meno il prezzo
remoto, **ma cambia l'oggetto valutato**: al frame annotato successivo si
confrontano i box attualmente visibili con la GT di quel frame. Il prezzo è
applicato una sola volta per intervallo decisionale REMOTE, anche se sono
state ammesse più richieste remote. La reward per l'azione a tempo `t` arriva
al frame annotato `t+1`; l'ultimo frame annotato termina l'episodio ed è
usato per la valutazione, non per una nuova azione. Un overlay assente vale
qualità zero. Non si assegnano reward ai frame intermedi non annotati.

Il core non carica dati di validation o test autonomamente: riceve PTS,
predizioni e indici annotati da un loader. Per un training rappresentativo
servono ancora inferenze dense sui **video train**; i replay densi validation
esistenti sono stati usati soltanto per verificare che il nuovo `step()`
riproduca il simulatore a loop chiuso già controllato. La parità di reward e
fonte visibile è esatta sui due video (52 e 59 step valutati, seed latenza
101), senza alcun aggiornamento del checkpoint o scelta di iperparametri.

Nel venv WSL `ppe-rl`, dalla directory `Baseline_tests/rl_simulator`:

```bash
python -m unittest discover -s . -p 'test_*.py' -v
python smoke_hybrid_quality_env.py
```

I test sintetici verificano il contratto Gymnasium, la causalità delle
osservazioni, il prezzo per intervallo, il confronto overlay/GT corrente e
lo scarto di una risposta remota obsoleta. Il profilo di latenza è ancora
campionato indipendentemente dalle baseline Wi-Fi/NPU: non riproduce burst
di rete, calore o un eventuale tracker Android. Prima del fit, separare
sempre i video per split e non usare il validation per tarare `PRICE` o
selezionare checkpoint sulla stessa metrica senza dichiararlo.
