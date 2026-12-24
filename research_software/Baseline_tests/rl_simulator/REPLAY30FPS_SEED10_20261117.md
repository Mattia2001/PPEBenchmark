# Primo replay temporale a ~30 FPS — PRICE 0.07, seed 10

Data: 17 novembre 2026. Checkpoint e normalizzatore congelati in
`runs/multiseed_20261116_091400/train_seed_10/`; nessun fit nuovo.
`replay_30fps_candidate.py` usa i PTS **reali** dei due video di validation
(`1.617` frame outbound, `1.803` return; circa `29,86` FPS) e le latenze
empiriche NPU locale / WiFi remoto. I due video test restano sigillati.

La policy decide solo sui frame annotati, circa una volta al secondo. Le
azioni sono ricalcolate causalmente dal checkpoint e verificate identiche ai
CSV di validation già salvati. Fra due decisioni lo scheduler mantiene la
modalità. Il replay temporale non esegue YOLO sui frame intermedi e non
inventa detection o ground truth: per essi stima soltanto ammissioni,
completamenti, scarti ed età del frame sorgente visibile. I ritardi sono
campionati indipendentemente dai profili misurati; il replay non riproduce
burst radio, contesa reale o latenza della futura implementazione Android.

Due regole di ammissione, con **la stessa traccia di azioni**:

- `decision_only`: una richiesta sul frame di ogni decisione (~1/s), più
  primo frame LOCAL forzato. Preserva il contratto delle richieste del train.
- `work_conserving`: prova ad ammettere ogni frame camera nella modalità
  corrente, ma solo quando il relativo backend è libero. Non accumula coda;
  al massimo una richiesta remota è in volo. L'azione del policy resta quella
  congelata a 1 Hz: questo ramo è una prova di carico **open-loop**, non una
  valutazione closed-loop dell'agente a 30 FPS.

Un risultato con indice sorgente più vecchio di quello già mostrato viene
scartato. Al passaggio LOCAL→REMOTE può ancora pubblicare un lavoro locale
già in corso prima del primo risultato remoto; non vengono ammessi altri
lavori locali. REMOTE→LOCAL scarta le eventuali risposte remote tardive.

| Video / ammissione | Locali / remote ammesse | Età mediana / P95 visibile | Età >500 ms | Switch |
| --- | ---: | ---: | ---: | ---: |
| Outbound, `decision_only` | 35 / 19 | 603 / 1038 ms | 61,2% | 1 |
| Outbound, `work_conserving` | 532 / 109 | 100 / 335 ms | 0,37% | 1 |
| Return, `decision_only` | 27 / 34 | 603 / 1071 ms | 63,1% | 2 |
| Return, `work_conserving` | 398 / 188 | 167 / 368 ms | 1,17% | 2 |

Le età sono `tempo camera corrente − PTS del frame dell'ultimo risultato pubblicato`,
non età reale misurata dal sensore sul Motorola. Un frame camera iniziale
rimane senza overlay in entrambi i video. Nel ramo work-conserving un solo
risultato è stato scartato perché più vecchio di quello visibile; il seed di
latenza usato qui non ha campionato errori remoti.

## Interpretazione

La macchina temporale può ricevere una camera ~30 FPS, conservare uno slot
remoto singolo e mantenere monotono l'indice del risultato pubblicato. Non
significa però che l'agente sia già pronto al deployment:

1. A ~1 richiesta/s l'overlay resta spesso vecchio più di 500 ms. Una camera
   a 30 FPS non equivale a 30 inferenze/s né a bounding box fresche.
2. Ammettendo lavoro quando possibile, l'età cala sensibilmente, ma le
   richieste remote aumentano di **5,74×** (outbound) e **5,53×** (return)
   rispetto al replay di training. Poiché `PRICE=0.07` è pagato *per richiesta
   remota*, la reward del modello addestrato non è trasferibile a questa
   diversa cadenza. Non è stata calcolata una reward sui frame non annotati.
3. La traccia delle scelte è congelata dal replay 1 Hz; le nuove pubblicazioni
   intermedie cambierebbero le osservazioni e quindi potrebbero cambiare le
   decisioni in un vero loop chiuso. Per provarlo servono detection sui frame
   intermedi, almeno su brevi tratti, e una specifica di ammissione fissata.

**Esito:** prova di timing informativa, non gate superato per Android. Prima
del trasferimento scegliere una cadenza di ammissione e allineare prezzo,
simulatore e scheduler a quella cadenza; poi verificare il loop chiuso su
brevi tratti con detection reali. I dati e i grafici riproducibili sono in
`runs/replay30fps_seed10_20261117_verified/` (`summary.csv`, `protocol.json`,
CSV dei tick/eventi e PNG per ciascun video/regola). I 15 test del simulatore
passano, inclusi i nuovi invarianti del replay a 30 FPS.
