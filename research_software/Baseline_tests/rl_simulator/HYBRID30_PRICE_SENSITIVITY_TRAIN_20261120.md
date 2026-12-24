# Sensibilità di PRICE sul solo train (20 novembre 2026)

## Protocollo e verifiche

Nessun nuovo fit, nessuna modifica ai box o alle latenze, nessun accesso a validation o test. Sono stati riutilizzati i replay statici LOCAL e REMOTE+LK del simulatore **30 FPS, decisioni ~1 Hz**, con i costi empirici del tracker sul Motorola già inclusi nei tempi simulati. Le 198 coppie (66 intervalli annotati × 3 seed di latenza) sono state appaiate per episodio, seed e frame di valutazione. Per ogni coppia è stata verificata la parità con il successivo replay con cache LK e l'identità `reward_REMOTO(0,07) = macroF1_REMOTO − 0,07`; LOCAL non paga prezzo. Tutti i 42 test automatici passano.

Per i cinque prezzi richiesti si ricalcola soltanto `vantaggio netto = macroF1_REMOTO − macroF1_LOCALE − PRICE`. Il confronto avviene tra **due traiettorie statiche complete** (always-local e always-remote), non è il rendimento controfattuale esatto di un singolo switch dentro una policy ibrida. Le immagini intermedie alimentano LK ma non ricevono una ground truth inventata: una riga di questa analisi equivale a un intervallo decisionale annotato.

## Distribuzione complessiva

| PRICE | Guadagno netto medio REMOTE−LOCAL | Intervalli REMOTE migliori | Intervalli LOCAL migliori |
|---:|---:|---:|---:|
| 0,035 | +0,00999 | 74/198 (37,4%) | 124/198 |
| 0,040 | +0,00499 | 74/198 (37,4%) | 124/198 |
| 0,045 | −0,00001 | 73/198 (36,9%) | 125/198 |
| 0,050 | −0,00501 | 73/198 (36,9%) | 125/198 |
| 0,055 | −0,01001 | 73/198 (36,9%) | 125/198 |

Il guadagno **lordo** medio del remoto è 0,0449916 punti di macro-F1 per intervallo: `PRICE≈0,045` azzera la media per algebra, ma **non** bilancia i segni 50/50. Prima del prezzo ci sono **74 guadagni lordi positivi, 80 pareggi esatti e 44 casi in cui LOCAL è migliore**. Qualsiasi `PRICE>0` rende i pareggi favorevoli a LOCAL. Solo **una** delle 198 coppie ha guadagno lordo nella fascia `(0,035; 0,055]`; perciò tutta la griglia cambia quasi solo l'altezza del reward, non l'insieme di intervalli favorevoli al remoto. I tre seed condividono gli stessi video: a `PRICE=0,045` i conteggi REMOTE sono rispettivamente 23, 24, 26 su 66, non 198 casi indipendenti.

Il recall aggregato dei guanti è 0,0758 LOCAL e 0,1667 REMOTE+LK; il remoto migliora, ma entrambi restano modesti nella metrica visibile a IoU 0,5. Non si può leggere la media di macro-F1 come prova di un vantaggio uniforme sui guanti.

## Dove il remoto conviene a `PRICE=0,045`

L'area persona è quella **osservata prima della scelta** dalla traiettoria LOCAL; è solo un proxy della distanza, non una misura metrica. I terzili train hanno tagli a `0,04693` e `0,07635`.

| Area persona | REMOTE migliore | Guadagno netto medio | Recall guanti LOCAL → REMOTE |
|---|---:|---:|---:|
| Piccola (proxy lontano) | 18/66 (27,3%) | −0,0254 | 0,045 → 0,182 |
| Intermedia | 33/66 (50,0%) | **+0,0472** | 0,008 → 0,129 |
| Grande (proxy vicino) | 22/66 (33,3%) | −0,0218 | 0,174 → 0,189 |

Il vantaggio non cresce monotonicamente al diminuire dell'area persona: è maggiore nel terzile **intermedio**. Un operatore molto lontano può essere difficile anche per il server, e i tre video/situazioni hanno visibilità diversa; questi numeri non autorizzano una soglia universale di distanza.

| Episodio train | REMOTE migliore | Guadagno netto medio | Tratto favorevole continuo massimo |
|---|---:|---:|---:|
| `morning_B_allPPE_outbound_0_180` | 2/15 | −0,0706 | 1 intervallo |
| `morning_B_allPPE_outbound_1200_1800` | 23/57 | +0,0296 | 6 intervalli |
| `morning_B_allPPE_return_0_300` | 0/27 | −0,0573 | nessuno |
| `morning_B_allPPE_return_750_1350` | 23/57 | −0,0026 | 4 intervalli |
| `morning_A_noVest_600_1050` | 25/42 | +0,0254 | 3 intervalli |

La lunghezza dei tratti è in **intervalli annotati (~1 s)**, non in frame consecutivi a 30 FPS. La presenza di tratti favorevoli lunghi, soprattutto nell'outbound tardivo, lascia spazio a una policy selettiva; il bilancio statico globale da solo non dice se PPO possa impararla dalle osservazioni disponibili.

## Decisione

**Nessun PRICE è stato selezionato in questa fase.** `0,045` è il break-even della media statica train, non un costo fisico misurato e non una garanzia di policy migliore; `0,035–0,055` non realizza il bilanciamento 50/50 ipotizzato. Se si decide di fit-tare a un prezzo inferiore a 0,07, va dichiarato come scelta progettuale in unità di macro-F1/interval e valutato con qualità visibile, quota di offload, switch e reward calcolata anche su un **prezzo di riferimento comune**; non confrontare direttamente reward ottimizzate con prezzi differenti. La selezione e il fit multi-seed a 21 feature sono un passaggio successivo.

## Artefatti

`audit_price_sensitivity_train.py` produce `intervals_by_price.csv`, `summary_by_price.csv`, `favorable_runs.csv`, `protocol.json` nella cartella `runs/hybrid30_flow_21f_seed10_20261120/price_sensitivity_train_20261120/`.
