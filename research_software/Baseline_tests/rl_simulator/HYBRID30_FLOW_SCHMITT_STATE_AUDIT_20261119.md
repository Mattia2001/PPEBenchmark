# Audit causale dello switch LOCAL → REMOTE (30 FPS + LK)

## Domanda e metodo

Perché il checkpoint PPO con Schmitt `(τ_on=0.46, τ_off=0.39)` torna spesso a LOCAL dopo un solo intervallo remoto? Questo audit non riaddestra, non cambia `PRICE=0.07` e non usa ground truth per spiegare la decisione.

Per ogni switch LOCAL→REMOTE si clona **lo stesso stato del simulatore appena prima della decisione**, inclusi generatori delle latenze. Un ramo esegue REMOTE e l'altro LOCAL per un intervallo; al passo successivo si interroga la stessa policy ricorrente su entrambe le osservazioni, partendo dal **medesimo stato LSTM precedente a tali osservazioni**. La differenza di `P(REMOTE)` tra i rami è quindi l'effetto a un passo dell'azione sul successivo stato osservato, non il risultato di due memorie pregresse diverse. La differenza tra la probabilità allo switch e quella del ramo LOCAL successivo quantifica la deriva temporale/ricorrente in assenza dello switch.

Per identificare quali parti dell'osservazione spiegano la differenza, le 22 feature sono divise in sei gruppi disgiunti: controllo (`source_available`, `mode_remote`, `pending_remote`, `last_action_remote`, tempo dalla decisione, `source_remote`), freshness (età sorgente/pubblicazione), person, helmet, vest, gloves. Si calcolano valori Shapley esatti sui **logit d'azione** per i sei gruppi (64 combinazioni) e ablazioni condizionali di ciascuna feature. Questi vettori misti sono interventi diagnostici che possono essere fuori dalla distribuzione di training: sono attribuzioni della funzione appresa, non prove che modificare una feature isolata migliorerebbe la policy in deployment.

Le 40 prove automatiche del simulatore passano. Sono stati esaminati 13 switch train in 3 dei 5 episodi e 9 switch nei 3 tratti validation; i tre seed di latenza per clip non sono campioni video indipendenti. La validation era già stata utilizzata negli esperimenti precedenti: il suo uso qui è descrittivo, non una nuova conferma indipendente.

## Decomposizione del crollo

| Split | Switch | P allo switch | P successiva se REMOTE | P successiva se LOCAL | Effetto dell'azione | Deriva senza switch | P remota ≤ 0,39 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 13 | 0,4844 | 0,3682 | 0,4666 | **−0,0984** | −0,0178 | 7/13 |
| Validation | 9 | 0,4709 | 0,2490 | 0,4244 | **−0,1754** | −0,0465 | 9/9 |

L'azione REMOTE causa dunque gran parte del salto al passo seguente. La memoria LSTM dell'actor è **identica prima** di leggere le due osservazioni successive per costruzione del fork; **diverge dopo** averle lette (distanza L2 media dello hidden state 0,730 train e 0,906 validation). Non è corretto dire che la LSTM “non c'entra”: elabora il nuovo input e memorizza la differenza. È però esclusa come spiegazione di una differenza *preesistente* fra i due rami al momento del confronto.

## Quali osservazioni contano

Valori Shapley medi del cambiamento nel **logit REMOTE** (negativo = osservazione del ramo remoto spinge verso LOCAL):

| Gruppo | Train | Validation |
|---|---:|---:|
| Flag di controllo/modalità | **−0,3470** | **−0,6189** |
| Freshness / età dei box | −0,0454 | −0,0631 |
| Guanti | −0,0299 | −0,1269 |
| Helmet | −0,0050 | −0,0289 |
| Person | +0,0042 | +0,0146 |
| Vest | +0,0024 | +0,0021 |

Nel gruppo di controllo le ablazioni **condizionali** sul train, sostituendo solo la feature indicata con il valore del ramo LOCAL, danno le variazioni medie di probabilità `P(remote obs) − P(remote obs con feature locale)`: `pending_remote −0,0370`, `last_action_remote −0,0311`, `mode_remote −0,0262`, `source_remote −0,0256`. In validation: rispettivamente `−0,0459`, `−0,0398`, `−0,0329`, `−0,0388`. Questi effetti non sono additivi: i flag cambiano insieme e interagiscono. La sola `person_area` ha effetto condizionale medio trascurabile (`+0,0012` sul train); non spiega il crollo.

Le sorgenti visibili REMOTE sono mediamente più vecchie (270 ms train, 279 ms validation) delle alternative LOCAL (75 e 78 ms). La freshness contribuisce, ma molto meno dei flag di percorso. Le feature guanti contribuiscono soprattutto nell'outbound di validation (Shapley medio `−0,414` nel gruppo), non nei due tratti return. Questa è un'ulteriore indicazione che una sola soglia sulle feature visive non risolve necessariamente la dinamica.

Esempio su validation outbound, seed 101: allo switch frame 1050 `P(REMOTE)=0,467`; al frame 1080 il ramo REMOTE scende a `0,213`, mentre l'alternativa LOCAL allo **stesso istante** è più alta. Il controllo Schmitt `τ_off=0,39` spegne quindi REMOTE subito. Il problema non è una piccola oscillazione attorno alla soglia: l'osservazione dopo l'offload contiene segnali operativi che la policy ha associato a un forte ritorno verso LOCAL.

## Interpretazione e decisione

La spiegazione più supportata dai dati è un **feedback di modalità**: l'azione REMOTE modifica i flag di controllo e la sorgente osservata, e il PPO interpreta quel nuovo stato come motivo per ridurre la preferenza per REMOTE. È una diagnosi del checkpoint e di questo simulatore, non una prova che i flag siano concettualmente errati. Rimuoverli, forzarli o aggiungere min-dwell senza un nuovo protocollo cambierebbe il problema e potrebbe nascondere costi reali o introdurre uno scollamento training/deployment.

Non è giustificato un nuovo sweep della stessa soglia Schmitt: `τ_off` dovrebbe essere molto basso per trattenere REMOTE nei casi osservati, rischiando di bloccare il ritorno LOCAL. Il prossimo esperimento utile è un'ablazione **sul solo train**, con ambiente e training coerenti, che separi i flag di *stato operativo necessario* dai segnali di *qualità visiva* e controlli se la policy usa i primi come scorciatoia. Solo dopo si decide se riaddestrare con osservazioni riformulate o introdurre una macchina a stati esplicita.

## Artefatti

`runs/hybrid30_flow_seed10_20261119_121047/schmitt_transition_state_audit/` contiene `protocol.json`, `train_transitions.csv`, `train_group_shapley.csv`, `train_feature_ablation.csv` e i corrispondenti CSV train+validation. Script riproducibile: `audit_schmitt_transition_state.py`. Il precedente protocollo di scelta delle soglie è in `schmitt_replay/frozen_selection.json`.
