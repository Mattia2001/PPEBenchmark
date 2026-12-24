# Campagna adaptive offloading — struttura predisposta

Questa struttura separa **condizione di rete**, **scenario**, **strategia** e **replica indipendente**. Le cartelle `rep_01`–`rep_03` sono vuote: non rappresentano test eseguiti. La matrice è una predisposizione operativa, da congelare dopo il collaudo di lunedì 30 novembre 2026.

## Cartelle

- `00_collaudo_lunedi_2026-11-30/`: prove brevi di Wi-Fi LAN, 5G+SmartVPN e verifica dell'export/ground truth. Tenere qui i pilot, mai mescolarli ai risultati core.
- `01_wifi_lan/`: confronto principale nella condizione più vicina al profilo di training. Scenari S1 = scena A tutti i DPI, S2 = scena B tutti i DPI, S3 = scena A senza guanti; ogni run include andata 2→8 m e ritorno 8→2 m. Per ogni scenario: `always_local_npu`, `always_remote_lk`, `adaptive_lk`, tre repliche. Solo per S1: `always_remote_senza_lk`, tre repliche per isolare l'effetto del tracker. Totale predisposto: 30 run.
- `02_5g_smartvpn/`: S1 e S2, tre strategie principali × tre repliche = 18 run. Eseguire dopo il Wi-Fi congelato.
- `03_5g_wireguard/`: identica matrice cellulare, **riservata** finché WireGuard non sarà disponibile e verificato. Non unire statisticamente i dati con SmartVPN.
- `90_protocollo_e_ground_truth/`: schede di esecuzione, definizioni di annotazione e manifest/hash condivisi. Le annotazioni riferite a una specifica run devono mantenere l'ID acquisizione e il collegamento al materiale sorgente.
- `91_analisi_confronti/`: area riservata a eventuali sintesi trasversali della campagna; l'analisi ordinaria di una run ora vive nella cartella `<nome ZIP>_analysis` accanto allo ZIP originale.
- `92_test_esplorativi_non_core/`: stress, ablation, debug e ripetizioni extra, separati dal confronto predefinito.

## Contenuto di ogni `rep_NN`

Conservare nella stessa cartella l'export ZIP originale dell'app, la scheda con distanza/PPE/luce/temperatura/rete e ora della run, gli eventuali frame o video di riferimento allineati, l'annotazione e l'esito dell'audit. Registrare SHA-256 e ID acquisizione; non rinominare i file dentro lo ZIP. Una replica è una nuova acquisizione completa, non un ritaglio temporale della precedente.

## Gate prima dei test quantitativi

Le strategie `always_remote_lk` e `adaptive_lk` vanno confrontate con la stessa coppia YOLO26n 640 FP32/NPU ↔ YOLO26n 960, stesse classi (helmet, safety vest, gloves), impostazioni camera/JPEG e versione app. Prima della matrice core servono: `always_remote_lk` implementato e verificato; log di ogni decisione a 1 Hz; immagini camera collegate ai risultati visualizzati per il ground truth. In assenza di immagini allineate, le acquisizioni live sono valide per comportamento e prestazioni operative, non per precision/recall/macro-F1.

## Export app, schema 12

L'APK predisposto per il collaudo include il checkbox Lucas–Kanade sia in **Adaptive offloading** sia in **Always offload**. Il relativo valore è salvato in `metadata.json`. Ogni ZIP contiene `routing_decisions.jsonl` e le immagini `images/decision_XXXXXX.jpg` campionate quando lo scheduler decide (circa 1 Hz), anche se il backend è occupato e non ammette una richiesta. Ogni riga registra route, probabilità remota per l'adaptive, osservazione causale a 21 feature, tempo e box **già visibili prima della decisione**. `imageReference` è nullo se la cattura JPEG fallisce; nei record `frames.jsonl` è valorizzato solo se il tentativo è stato ammesso su quello stesso callback. `visibleLkApplied=false` distingue un overlay grezzo dal risultato effettivamente tracciato, anche quando la sorgente remota è scaduta dal buffer LK.

La codifica JPEG a 1 Hz è identica nelle tre strategie, ma introduce overhead: nel collaudo misurare `imageCaptureMs` e la frequenza effettiva del campionamento prima delle run quantitative. Le immagini non trasformano i video live in un ground truth automatico: richiedono annotazione manuale dei campioni e confronto con i box visibili al rispettivo istante, tenendo conto dell'età della sorgente. La build e i test automatici non sostituiscono il collaudo end-to-end con camera e rete reali.

## Notebook di analisi dei test

Aprire [01_adaptive_field_analysis.ipynb](01_adaptive_field_analysis.ipynb) con il kernel **PPE RL (WSL)** dalla cartella `Offloading_tests`. Nella prima cella compilare soltanto `ZIP_FILES` con il percorso esplicito dello ZIP originale, ad esempio `ZIP_FILES = [r"/mnt/c/.../EXP_....zip"]`. Per iniziare basta **una sola run del collaudo**. Scenario, link e replica sono etichette ricavate esclusivamente dalle cartelle canoniche, se presenti; in caso contrario la run resta distinta dalle altre. Non usare glob sull'intera matrice: l'elenco degli archivi analizzati deve essere riproducibile. Il kernel richiede `numpy`, `pandas`, `matplotlib`, `Pillow`, `IPython`; `pandas` è stato aggiunto al venv WSL il 28 novembre 2026.

Il notebook salva una cartella `<nome ZIP>_analysis` accanto a ogni ZIP con tabelle per run, grafico LOCAL/REMOTE + `P(REMOTE)` + area persona + età box + tempi, figura delle risorse e contact sheet per controllare l'allineamento geometrico. I testi nei grafici sono in inglese. Se sono indicati più ZIP, le sintesi descrittive condivise finiscono nella cartella di analisi del primo ZIP. Legge anche le baseline storiche schema 10/11 per i **soli KPI operativi**; queste non hanno il registro delle decisioni. Confronti 1:1 richiedono run nuove con la stessa scena, coppia di modelli, camera, link e durata. Le medie fra frame non sono repliche indipendenti.

Le acquisizioni con `adaptiveExploratory=true` restano analizzabili singolarmente, ma vengono segnalate e tenute fuori dai confronti aggregati del protocollo ufficiale.

Per la qualità, il notebook crea `annotation_template.csv` nella cartella di analisi di ogni run schema 12. Si possono annotare i JPEG più avanti, anche nella seconda settimana di dicembre, senza ripetere la run: mettere `annotated=true` e inserire una riga per ogni oggetto con classe e box normalizzato, quindi rieseguire il notebook. Il CSV esistente non viene sovrascritto e viene rilevato automaticamente. Solo allora sono prodotti macro-F1@0,5 e TP/FP/FN, precision e recall per classe **sui campioni annotati con risultato già visibile**. I campioni senza overlay visibile sono esclusi, non interpretati come veri negativi. La reward del simulatore non è riportata come KPI live senza ground truth e un protocollo di prezzo esplicito.

Il codice di analisi è in `adaptive_field_analysis.py`; `adaptive_field_analysis_source.py` è la sorgente ispezionabile del notebook. Dopo modifiche alla sorgente, rigenerare l'IPYNB con `python build_adaptive_notebook.py`. Test sintetici: `python -m unittest test_adaptive_field_analysis -v` nel venv PPE RL. Questi test non leggono i quattro video sigillati né i dati delle future run.
