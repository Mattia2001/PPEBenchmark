# Verifica strutturale delle 22 osservazioni (20 novembre 2026)

## Perimetro

Nessun fit, modifica della reward o accesso alla validation/test. Sono state raccolte **594 osservazioni train** dai cinque episodi densi a 30 FPS, con decisioni ~1 Hz, tre seed di latenza (101–103) e tre controller (`always_local`, `always_remote`, Schmitt 0,46/0,39). Il replay mantiene il tracker LK e la sua latenza modellata. I 41 test automatici passano, incluso un controesempio sintetico con offload lento.

Le 594 righe **non sono 594 scene indipendenti**: ripetono gli stessi cinque episodi sotto controller e seed diversi. Le identità sono state verificate anche nel codice; le correlazioni sono soltanto descrittive di questo campione.

## Identità strutturali (valgono per costruzione)

| Feature | Risultato | Conseguenza |
|---|---|---|
| `mode_remote` (indice 1) e `last_action_remote` (3) | Sempre identiche: `reset()` le inizializza entrambe LOCAL, `step()` le assegna entrambe all'azione eseguita. | **Prima ablazione: togliere solo `last_action_remote`** dall'input della policy; mantenere `mode_remote`. |
| `helmet_present` (13), `vest_present` (17), `gloves_present` (21) | Per ciascuna classe: `present == (count > 0)`. | Le tre flag sono matematicamente ricostruibili dai rispettivi count. Se testate, eliminarle **una alla volta**, mantenendo il count; eliminare il count invece perderebbe la molteplicità. |

Queste identità non significano che un checkpoint già addestrato possa ricevere un vettore più corto: richiedono ambiente, normalizzazione e nuovo fit coerenti.

## Relazioni empiriche dei cinque episodi train

- `source_remote` e `mode_remote` coincidono in tutte le **594 decisioni campionate**, ma **non** sono equivalenti per costruzione. Il test sintetico con remoto lento trova `mode_remote=1`, `pending_remote=1`, `source_remote=0`: l'app ha scelto REMOTE, mentre l'ultimo box visibile viene ancora da LOCAL. Rimuovere la provenienza dei box solo per la correlazione di questo dataset rischierebbe di togliere informazione proprio durante un handover o con 5G lento.
- `pending_remote` differisce da `mode_remote` in **28/594** righe: non è un duplicato.
- `source_available` e `helmet_present` valgono sempre **1** nelle osservazioni train campionate. Non è una garanzia dell'ambiente: mancano esempi decisionali con sorgente visibile assente e, nei tre video sorgente usati per questo training denso, non c'è uno scenario dedicato `noHelmet`. Togliere le due feature perché costanti qui confonderebbe assenza di variabilità del dataset con ridondanza strutturale.
- `person_area` e `helmet_area` hanno Pearson **0,966**: è plausibile che crescano insieme per prospettiva, ma misurano oggetti diversi e la correlazione non dimostra intercambiabilità.
- `vest_count` e `vest_confidence` hanno Pearson **0,959**; `vest_count` e `vest_present` **0,985**. Le assenze portano tutte a zero e gonfiano la correlazione. Count, confidenza e area mantengono significati diversi quando il vest è presente.
- `time_since_previous_decision_s` è zero alla prima decisione dell'episodio (~7,6% delle righe) e altrimenti quasi sempre ~1,004 s. Può essere in larga misura un indicatore di inizio episodio nel replay a 1 Hz, ma va valutato separatamente prima di rimuoverlo: il passo decisionale operativo potrebbe non essere perfettamente periodico.

La matrice delle 594 osservazioni ha rango grezzo **19/22** e rango dopo centratura **18/22**. Questo riflette soprattutto i tre flag di modalità/provenienza identici *nel campione* e le colonne costanti; il rango lineare **non** rileva tutte le relazioni non lineari, come `present == (count > 0)`.

## Ordine d'ablazione proposto

1. **21 feature:** rimuovere solo `last_action_remote` (duplicato garantito). Tenere `mode_remote`, `pending_remote`, `source_remote` e tutte le feature visive. Confrontare con baseline 22 feature a stesso `PRICE=0,07`, dati, budget, seed e normalizzazione riaddestrata per variante.
2. Se il primo confronto è interpretabile, testare **una alla volta** le flag `helmet_present`, `vest_present`, `gloves_present`, mantenendo i rispettivi count. Il fatto che `helmet_present` sia sempre 1 nel train rende quel singolo confronto poco informativo per scenari senza casco.
3. Solo come esperimento successivo, valutare `source_remote` e/o il tempo dal passo precedente, senza considerarli già ridondanti. Prima servirebbe almeno una prova con handover/pending più lungo nel **train**, perché i campioni attuali non distinguono `source_remote` da `mode_remote` ai tempi decisionali.

La prima rimozione è una pulizia strutturale, **non** una spiegazione certa del collasso della policy: gli altri flag di modalità restano presenti. Qualunque miglioramento dopo il fit dovrà essere verificato su più seed e confrontato con la baseline 22f; non va attribuito automaticamente alla causalità di un singolo input.

## Artefatti

`audit_observation_structure_30fps.py` produce `train_observations.csv`, `feature_stats.csv`, `high_correlation_pairs.csv`, `invariants.json` in `runs/hybrid30_flow_seed10_20261119_121047/observation_structure_audit/`. Il test del caso con remoto pendente è `test_observation_structure_30fps.py`.
