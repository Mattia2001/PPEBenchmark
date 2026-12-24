# Protocollo per la curva qualità–offload

Decisione preliminare: il replay di isteresi probabilistica in
`runs/hysteresis_20261116_143100/analysis.md` non migliora in modo robusto
le policy. Non adottare smoothing né dwell. Partire dalla configurazione
**22 feature / 0 ms** con sette video train e due validation, mantenendo i
video test sigillati.

1. Fissare in anticipo i prezzi remoti candidati: `0.005, 0.015, 0.03, 0.05,
   0.07, 0.08`. Il prezzo 0.07 ha già i checkpoint multi-seed; gli altri
   richiedono fit indipendenti con seed `10, 20, 30, 40, 50`, 32.768 step,
   stessa architettura, normalizzazione e split. Non riutilizzare un modello
   addestrato con un prezzo diverso come se fosse un nuovo punto della curva.
2. Per ogni prezzo/seed/video, misurare separatamente qualità grezza
   (somma/media macro-F1 sulle richieste pubblicate), quota e numero di
   richieste remote, reward con il prezzo corrispondente, switch, errori e
   risposte scartate. Riportare il risultato per ciascuno dei **due** video,
   oltre alla media fra training seed. I tre seed di latenza non sono nuovi
   video indipendenti.
3. Tracciare qualità grezza contro quota offload. Una condizione è sul fronte
   di Pareto solo se nessun'altra dà qualità almeno pari con offload non
   maggiore e una disuguaglianza stretta. Mostrare dispersione per seed e
   identificare collassi always-local, always-remote, inversioni e chattering:
   una media favorevole non basta per scegliere il controller.
4. Confrontare sullo stesso replay always-local, always-remote e una regola
   di soglia su `person_area` calibrata **solo sui train**. Un controller
   random con seed fissati è facoltativo e non è un riferimento operativo.
5. Le latenze possono essere riportate come quantità empirica separata;
   variare `PRICE` non introduce una penalità di latenza nella reward e non
   autorizza a chiamare l'asse qualità–offload «qualità–latenza». Evitare
   stime energetiche prive di misure.

Questo file fissa il protocollo, **non** contiene risultati Pareto. Lo sweep
multi-seed è concluso; risultati e limitazioni sono riportati in
`PARETO_RESULTS_20261116.md`, senza modificare prezzi o split fissati qui.
