# Replay ibrido esteso — ritorno fino a 50 s

Data: 18 novembre 2026. Run finale: `runs/hybrid_closed_loop_20261118_162021/`. Checkpoint invariato: `PRICE=0.07`, train seed 10, 22 feature, senza dwell. Video test ancora sigillati.

## Dati aggiunti e controlli

- Seconda tranche sul solo `afternoon_A_allPPE_return`: frame sorgente **1231–1500** inclusi, 270 frame (~41–50 s), 9 annotati. I frame già annotati sono stati verificati pixel per pixel e per PTS rispetto al replay preesistente.
- Runner NPU Motorola: 270/270 predizioni, `YOLO26n_640_fp32`, SHA-256 `a6dbc77ae77382c9cf2d96c4269a063fd5e4537f5f97f2d2d9db85867fa2a571`, backend NPU senza fallback segnalato.
- Runner remoto Termux/VPN: 270/270 predizioni, `yolo26n-ppe-v2-960`, SHA-256 `1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540`, `cuda:0`, surrogato 720p JPEG80. Ordine, dimensioni, chiavi e 1.419 box validati.
- Replay combinato: 1.023 frame densi (753 originali + 270 nuovi), 37 annotati. I 19 test del simulatore passano. L'allontanamento non ha nuovi dati e produce gli stessi risultati della run precedente.

## Cosa cambia nel ritorno

| Traccia | Passaggi osservati |
| --- | --- |
| Policy 1 Hz congelata | LOCAL→REMOTE ~3 s; REMOTE→LOCAL ~37 s |
| Loop chiuso, seed latenza 101 e 102 | LOCAL→REMOTE ~1 s; resta REMOTE per tutta la finestra densa fino a ~50 s; REMOTE→LOCAL ~51 s, **fuori** dalla finestra |
| Loop chiuso, seed latenza 103 | LOCAL→REMOTE ~1 s; REMOTE→LOCAL ~45 s; nuovo LOCAL→REMOTE ~46 s; ritorno LOCAL definitivo ~52 s, fuori dalla finestra |

La seconda tranche dimostra che il ritorno apparentemente regolare a ~42–44 s nella run precedente non era robusto: quel punto cadeva dopo la fine delle detection dense e la simulazione era tornata ai soli campioni ~1 Hz. Con feedback fresco, due seed rimangono REMOTE più a lungo e uno oscilla. I tre seed cambiano solo il campionamento delle latenze, **non** sono tre nuovi addestramenti.

La qualità sotto confronta su ogni frame decisionale annotato i box effettivamente visibili con la GT del frame corrente. L'utilità è macro-F1 visibile meno `0.07 × quota di intervalli REMOTE`; non è la reward di training, che giudicava ogni detection sul proprio frame sorgente. Sono 11 decisioni annotate outbound e 25 return nelle finestre dense; non si inventa qualità sui frame intermedi non annotati.

| Video; media su seed latenza 101–103 | Always-local | Loop chiuso | Differenza |
| --- | ---: | ---: | ---: |
| Outbound: utilità visibile | **0.758** | 0.714 | −0.044 |
| Return esteso: F1 guanti visibile | **0.384** | 0.363 | −0.021 |
| Return esteso: utilità visibile | **0.826** | 0.718 | **−0.108** |

Nel ritorno esteso la policy usa REMOTE in 25/25 intervalli densi per i seed 101–102 e 24/25 per il seed 103; `always-local` è superiore persino sui guanti in media. Nella nuova tranche l'area della persona rilevata dal remoto è il **71,8%** di quella rilevata dal locale in mediana (270 coppie). Questa differenza di scala è compatibile con il ritorno tardivo e con l'oscillazione quando cambia il modello che produce la feature, ma da sola non prova la causa.

## Decisione

**No-go per promuovere il checkpoint attuale come policy efficace per la pipeline Android o per test sul campo.** Il pattern di allontanamento rimane valido, ma il ritorno non è stabile con feedback denso e la metrica di utilità visibile è sotto `always-local`. Una terza tranche oltre 50 s non è necessaria per stabilire questo no-go: l'intero tratto 41–50 s è già coperto e mostra il problema. Un pilot Android puramente strumentato rimane possibile, ma non va presentato come validazione di un beneficio.

Prossima iterazione: costruire replay densi sui video **train**, allenare/valutare una reward coerente con i box visibili e il prezzo per intervallo, e verificare la calibrazione della feature `person_area` tra locale e remoto. Selezione dei candidati sui video di validation, test sigillato solo alla fine. Cambiare soltanto `PRICE` del checkpoint congelato non cambia le sue azioni.

File riproducibili: `summary.csv`, `visible_utility.csv`, log di decisioni/job/tick e grafici nella directory della run finale; estratti e predizioni della tranche in `../Video_ground_truth/quality_transition_return_extension_v1/`.
