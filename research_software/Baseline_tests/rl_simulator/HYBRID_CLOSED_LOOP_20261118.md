# Replay ibrido a loop chiuso — candidato 0.07 / seed 10

Data: 18 novembre 2026. Run verificata: `runs/hybrid_closed_loop_20261118_152654/`. Checkpoint e normalizzatore **non** sono stati riaddestrati. I video test restano sigillati.

## Protocollo

- Video di validation: `afternoon_A_allPPE_outbound` e `afternoon_A_allPPE_return`.
- Decisione sui frame originariamente annotati (~1 Hz). Tra le decisioni, modalità costante; a ogni frame camera (~30 FPS), si ammette il frame più recente solo se il backend scelto è libero. Nessuna coda.
- Le detection locali NPU e remote GPU sono quelle dei runner reali sui 753 frame delle finestre dense (301 outbound, 452 return). Fuori da esse sono disponibili solo i replay preesistenti a ~1 Hz: la storia dell'episodio è causale, ma **le metriche temporali a 30 FPS si riferiscono solo alle finestre dense**.
- Le latenze sono campionate dai profili empirici NPU e Wi-Fi per tre seed di valutazione (101–103). Non sono misure live di questa run; non modellano burst o contesa radio. Il remoto usa il surrogato 720p JPEG80 già concordato.
- La LSTM riceve solo box effettivamente pubblicati prima della scelta. Un risultato con indice sorgente precedente a quello visibile non può sostituire l'overlay. Prima scelta forzata LOCAL. Nessun dwell o smoothing. `PRICE=0.07` viene contato **per intervallo decisionale REMOTE**, non per richiesta remota.
- Ground truth disponibile sui 28 frame annotati delle finestre; 27 di essi sono decisioni (il frame 0 del return è LOCAL forzato). Nessuna qualità è imputata ai frame non annotati.

## Risultati

Le transizioni sono stabili nei tre seed di **latenza**, che non equivalgono a tre nuovi seed di training:

| Video | Traccia congelata ~1 Hz | Loop chiuso 30 FPS | Finestra densa |
| --- | --- | --- | --- |
| Outbound | LOCAL→REMOTE a 35,1 s | LOCAL→REMOTE a **31,1 s**, in tutti e tre i seed | ~30–40 s |
| Return | LOCAL→REMOTE a 3,0 s; REMOTE→LOCAL a 37,2 s | LOCAL→REMOTE a **1,0 s**; REMOTE→LOCAL a **42,2–44,2 s** | ~0–7 s e ~33–41 s |

Nessuna oscillazione aggiuntiva: una transizione outbound, due return. Il ritorno a LOCAL avviene però **dopo** la seconda finestra densa, quando il replay dispone di nuovo soltanto di detection a ~1 Hz; il suo istante non è certificato a 30 FPS. Nelle finestre dense il loop chiuso usa REMOTE in 10/11 intervalli outbound e 16/16 return. L'età P95 dei box visibili è 368–502 ms outbound e ~402 ms return, secondo il seed di latenza.

Per valutare l'overlay, su ciascun frame decisionale annotato abbiamo confrontato i box **visibili in quell'istante** con la GT del frame corrente (macro-F1, IoU 0.5). L'utilità sotto è la macro-F1 visibile media meno `0.07 × quota di intervalli REMOTE`; non è la reward di training, che valutava le detection sul proprio frame sorgente.

| Video, media su 3 seed di latenza | Always-local | Loop chiuso | Differenza loop−local |
| --- | ---: | ---: | ---: |
| Outbound: F1 guanti visibile | 0.121 | **0.413** | +0.292 |
| Outbound: utilità visibile | **0.758** | 0.714 | **−0.044** |
| Return: F1 guanti visibile | 0.156 | **0.238** | +0.082 |
| Return: utilità visibile | **0.758** | 0.682 | **−0.076** |

La maggiore qualità sui guanti è reale nel campione annotato, ma la macro-qualità visibile non cresce abbastanza da pagare il prezzo remoto scelto. Il confronto retrospettivo della qualità dei modelli *sul proprio frame* dà invece un vantaggio netto al candidato sull'episodio completo: è proprio la distinzione tra qualità della detection e qualità dei box mostrati su un live preview in movimento. Solo 3 frame annotati outbound e 5 return sono stati effettivamente ammessi e pubblicati nella rispettiva finestra al seed 101; la metrica visibile può comunque essere calcolata su tutti i frame annotati perché confronta l'ultimo overlay pubblicato con la GT corrente.

Un possibile contributo al ritorno tardivo: nella finestra return 990–1230 l'area della persona stimata dal remoto è sistematicamente minore (mediana rapporto remoto/locale **0.756**, 241 coppie). La policy vede quindi un segnale di distanza dipendente dal percorso; questa è un'**ipotesi causale da verificare**, non una diagnosi dimostrata. Anche la freschezza delle osservazioni differisce da quella del training a ~1 Hz.

## Decisione provvisoria

**Non promuovere ancora il checkpoint come policy validata per la pipeline Android o per test sul campo.** Il pattern qualitativo di andata/ritorno c'è, ma nei due tratti densi non batte `always-local` sulla metrica coerente con box visibili e prezzo per intervallo; il ritorno è coperto solo parzialmente dalle inferenze dense. Conservare il checkpoint come baseline e, se utile, come candidato per un **pilot Android strumentato** senza pretesa di efficacia. Prima di un gate positivo: chiarire l'obiettivo di qualità visibile/AoI nella reward, calibrare le feature tra percorsi, estendere la finestra densa oltre il ritorno effettivo e ripetere il replay. Non aprire i video test per questa taratura.

Output riproducibili: `summary.csv`, `visible_utility.csv`, CSV di decisioni/job/tick per seed, grafici delle finestre e grafici full-episode `*_closed_vs_frozen_seed101_full.png`. I 19 test del simulatore passano.
