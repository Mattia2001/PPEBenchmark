# Esperimento fattoriale: dwell e 23ª feature

16 novembre 2026. Quattro condizioni addestrate con gli stessi sette video
train, due validation, cinque seed (10/20/30/40/50), 32.768 timestep per
seed, `PRICE=0.07`, RecurrentPPO e normalizzazione train-only identici.
Tre seed di latenza in validation sono mediati *entro* la stessa coppia
seed/video: non sono video indipendenti. Nessun test sigillato è stato usato.

| Osservazione | Scheduler senza dwell | Scheduler con dwell 2 s |
| --- | --- | --- |
| 22 feature | [run esistente](runs/multiseed_20261116_091400) | [nuovo fit](runs/multiseed_22features_2000ms_20261116_113212) |
| 23 feature | [nuovo fit](runs/multiseed_23features_0ms_20261116_113213) | [run esistente](runs/multiseed_dwell_20261116_102149) |

Nella condizione 23 feature senza dwell, la 23ª componente è **sempre zero**:
controlla l'effetto della dimensione/input della rete, non una feature
temporale informativa. La condizione 22 feature con dwell nasconde invece il
tempo residuo del blocco all'agente e rende il problema parzialmente
osservabile. I due nuovi fit sono quindi controlli diagnostici, non candidati
automatici al deployment.

## Medie validation sui cinque training seed

| Condizione | Outbound: reward / switch / richieste remote | Return: reward / switch / richieste remote |
| --- | ---: | ---: |
| 22f / 0 ms | 44.527 / 7.80 / 27.53 | 49.404 / 7.40 / 23.67 |
| 23f / 0 ms | 44.290 / 4.20 / 18.40 | 49.367 / 7.20 / 15.93 |
| 22f / 2000 ms | 44.255 / 2.20 / 11.40 | 49.409 / 2.00 / 21.40 |
| 23f / 2000 ms | 44.548 / 5.40 / 29.40 | 49.414 / 5.40 / 38.33 |

Baselines per video: outbound always-local 43.458, always-remote 44.657;
return always-local 49.492, always-remote 48.908. Nessuna delle quattro
condizioni batte in media always-local sul return. Le differenze medie sono
piccole rispetto alla varietà delle policy per seed e non vanno trattate come
evidenza statistica forte con due soli video validation.

## Diagnostica per seed

Gli switch effettivi medi (outbound / return) sono:

| Condizione | Seed 10 | Seed 20 | Seed 30 | Seed 40 | Seed 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 22f / 0 ms | 1 / 2 | 13.67 / 6.33 | 1 / 1 | 22.33 / 26.67 | 1 / 1 |
| 23f / 0 ms | 0 / 1 | 3 / 4 | 10 / 17 | 8 / 14 | 0 / 0 |
| 22f / 2000 ms | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 10 / 9 |
| 23f / 2000 ms | 1 / 1 | 1 / 2 | 1 / 1 | 1 / 2 | 23 / 21 |

- Il seed 10 **non** si inverte in ogni condizione: 22f/0ms mostra la
  transizione desiderata; 23f/0ms è always-remote sull'outbound ma passa
  LOCAL→REMOTE nel return; 22f/2000ms è always-local; 23f/2000ms produce
  l'inversione piena. Non si può attribuire il fenomeno alla sola feature o
  al solo dwell.
- Il seed 50 **non** oscilla sempre: 23f/0ms è always-local, mentre le due
  condizioni con dwell producono 10/9 e 23/21 switch. Un basso numero di
  switch non equivale però a una buona policy: nel 22f/0ms il return termina
  ancora REMOTE quando la persona è vicina.
- Nel 22f/2000ms tre seed (10, 30, 40) sono always-local su entrambe le
  validation. La media di 2.2/2.0 switch sembra buona solo perché include
  questi collassi. Il seed 20 ha una transizione outbound ma non torna al
  locale nel return; il seed 50 oscilla.
- Nel 23f/2000ms i seed 20/30/40 sono più ordinati, ma il seed 10 è invertito
  e il 50 oscilla. La 23ª feature rende il vincolo osservabile ma non
  garantisce convergenza stabile.

La [figura comparativa](runs/factorial_dwell_feature_20261116.png) mostra
switch e reward rispetto ad always-local per ciascun seed e video. I
`results.csv`, checkpoint, normalizzatori e timeline restano nelle quattro
directory delle run.

## Conclusione

L'ipotesi che il seed 10 sia spiegato quasi certamente da **uno** dei due
fattori non è corroborata. La policy è sensibile alla combinazione tra
architettura/input, vincolo e casualità del fit. Per ora non adottare il dwell
come correzione della policy. Il prossimo passo non dovrebbe essere aumentare
la durata del blocco: prima occorre scegliere una strategia di selezione e
validazione che penalizzi collassi e oscillazioni, e verificare se le
osservazioni/reward rendono il vantaggio remoto abbastanza prevedibile.
