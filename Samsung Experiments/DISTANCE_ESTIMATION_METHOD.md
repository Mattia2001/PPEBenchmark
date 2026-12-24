# Stima della distanza dell'operatore dalla bounding box della persona

## Obiettivo e natura della misura

La procedura stima la distanza approssimata tra fotocamera e operatore usando
la bounding box `person` gia prodotta dal detector. Non viene eseguita una
seconda rete neurale e non viene aggiunto un costo di inferenza significativo:
il calcolo richiede soltanto poche operazioni sui metadati della detection.

La distanza risultante non e una misura metrologica. E una stima calibrata per
una determinata fotocamera, inquadratura e configurazione sperimentale, pensata
principalmente per:

- distinguere fasce operative come vicino, medio e lontano;
- descrivere la difficolta visiva del frame;
- fornire una feature economica all'algoritmo di offloading;
- correlare scala apparente, confidenza e disponibilita delle detection.

## 1. Annotazione temporale della distanza

Durante ogni registrazione l'operatore parte da oltre 15 metri e si avvicina
progressivamente alle posizioni nominali di 15+, 11, 9, 7, 5, 3 e 1 metro.
Guardando il video vengono annotati, per ogni distanza, gli intervalli:

- `start_video_s`: inizio della permanenza presso il riferimento;
- `end_video_s`: fine della permanenza;
- `distance_m`: distanza nominale;
- `video_offset_s`: disallineamento tra l'origine temporale del video e quella
  della telemetria dell'app.

La sincronizzazione usa la relazione:

```text
video_time_s = elapsed_from_acquisition_s + video_offset_s
```

Un frame viene associato a una distanza annotata quando il suo tempo video
ricade nell'intervallo corrispondente. I periodi di transizione tra due
riferimenti restano senza ground truth di distanza.

La fascia `15+ m` e trattata come dato censurato: e utile nelle statistiche di
confidenza e detection rate, ma non viene usata come se rappresentasse
esattamente 15 metri durante la regressione.

## 2. Feature geometrica

Per ogni frame viene selezionata la persona primaria e calcolata l'altezza
normalizzata della sua bounding box:

```text
h = bbox_person_height_px / frame_height_px
```

La normalizzazione rende la feature indipendente dalla dimensione numerica del
frame, pur non eliminando la dipendenza da ottica, orientamento della camera,
posa e ritaglio della persona.

Per costruire gli anchor di calibrazione vengono mantenuti i frame che hanno:

- una distanza esatta annotata, quindi diversa dalla fascia `15+`;
- altezza normalizzata positiva;
- confidence della persona almeno pari a 0,25.

Per ogni distanza viene poi usata la mediana dell'altezza normalizzata. In
questo modo una sosta piu lunga non pesa maggiormente nella regressione e la
stima risulta meno sensibile al jitter delle bounding box.

## 3. Modelli candidati

Vengono confrontati due modelli leggeri.

### Relazione inversa

```text
d = a / h + b
```

dove `d` e la distanza e `h` l'altezza normalizzata della persona. La forma e
ispirata al modello pinhole: a parita di altezza reale, un soggetto piu lontano
occupa una frazione minore dell'immagine.

### Relazione di potenza

```text
log(d) = a * log(h) + b
d = exp(b) * h^a
```

Questo modello ammette una relazione non perfettamente inversa e puo assorbire
in parte gli effetti di prospettiva, inclinazione e comportamento sistematico
della bounding box. In una calibrazione fisicamente coerente l'esponente `a`
e normalmente negativo.

Entrambi i modelli vengono stimati con minimi quadrati.

## 4. Selezione con leave-one-distance-out

La selezione non viene effettuata usando direttamente l'errore sul medesimo
insieme impiegato per il fitting. Si applica una validazione
leave-one-distance-out:

1. si esclude una distanza nominale;
2. si addestra il modello sulle distanze rimanenti;
3. si predice la distanza esclusa;
4. si calcola l'errore assoluto;
5. si ripete la procedura per tutte le distanze disponibili.

Per ciascuna famiglia viene calcolata la media degli errori assoluti, indicata
nel notebook come `LODO MAE`. Viene scelto il modello con il valore minore e,
infine, questo viene nuovamente calibrato usando tutti gli anchor esatti.

Negli esperimenti svolti sono stati selezionati:

| Esperimento | Modello | LODO MAE approssimativo |
|---|---|---:|
| YOLO26n 640, esperimento 1 | potenza | 0,62 m |
| YOLO26n 640, esperimento 2 | potenza | 0,57 m |
| YOLO26n 960 | inverso | 0,86 m |

Il notebook produce anche MAE ed errore assoluto mediano a livello di frame.
Questi ultimi sono descrittivi ma piu ottimistici, perche il modello finale e
stato calibrato sugli stessi anchor. Il LODO MAE e la misura piu adatta per
valutare la capacita di interpolare una distanza non usata nel fitting.

## 5. Limiti

La relazione non e universale. Puo cambiare quando variano:

- dispositivo, focale, zoom digitale o rapporto di crop;
- altezza, posizione e inclinazione della fotocamera;
- altezza reale, posa e orientamento dell'operatore;
- visibilita dei piedi o della testa;
- selezione della persona primaria in scene affollate;
- accuratezza e jitter della bounding box;
- posizione dell'operatore rispetto al centro dell'immagine.

Una persona tagliata dal bordo del frame puo apparire molto piu bassa senza
essere piu lontana. Analogamente, una persona piegata o seduta viola
l'assunzione antropometrica implicita. Se `person` non viene rilevata, la
distanza non puo essere stimata con questo metodo.

Per questi motivi, nell'algoritmo di offloading e preferibile conservare anche
le feature originali `person_height_norm` e `person_area_norm`, evitando di
dipendere esclusivamente dalla conversione in metri.

## 6. Tecniche alternative

### Altezza o area normalizzata senza conversione in metri

Si usa direttamente la scala apparente della persona o dei PPE.

**Vantaggi**

- costo computazionale trascurabile;
- nessuna calibrazione metrica obbligatoria;
- feature direttamente collegata alla difficolta del detector;
- adatta al decisore di offloading.

**Svantaggi**

- non produce una distanza interpretabile in metri;
- resta sensibile a posa, crop e orientamento.

Per il progetto corrente e l'alternativa preferibile come feature primaria.

### Modello pinhole con altezza reale nota

Con focale calibrata `f`, altezza reale della persona `H` e altezza in pixel
`h_px`, si usa approssimativamente:

```text
d = f * H / h_px
```

**Vantaggi**

- relazione fisica semplice e interpretabile;
- costo di calcolo quasi nullo;
- non richiede apprendimento.

**Svantaggi**

- richiede parametri intrinseci e altezza reale del soggetto;
- molto sensibile a posa, inclinazione e bounding box incompleta;
- deve essere ricalibrato se cambiano zoom o camera.

### Omografia del piano di terra

Con camera fissa e piano di calpestio noto, il punto inferiore della bounding
box viene proiettato sul piano mediante un'omografia calibrata.

**Vantaggi**

- buona accuratezza su un'area di lavoro fissa;
- non dipende dall'altezza della persona;
- costo runtime molto basso.

**Svantaggi**

- richiede camera immobile e piano approssimativamente planare;
- perde validita se il telefono viene spostato o inclinato;
- il punto di contatto dei piedi deve essere visibile e affidabile.

E una soluzione forte per telecamere industriali fisse, meno adatta a uno
smartphone portatile.

### Marker ArUco, AprilTag o riferimenti di dimensione nota

Marker posizionati nell'ambiente permettono di ricavare posa e scala della
camera oppure di validare le distanze annotate.

**Vantaggi**

- elevata precisione e ripetibilita;
- ottima ground truth sperimentale;
- elaborazione eseguibile offline, senza influire sulla latenza dell'app.

**Svantaggi**

- richiede preparazione dell'ambiente e marker visibili;
- non e una soluzione generale per l'uso operativo;
- possibili problemi con distanza, occlusione e illuminazione.

E una delle migliori opzioni per rendere futuri esperimenti piu rigorosi.

### Calibrazione con scacchiera e riferimenti sul pavimento

Una checkerboard consente di calibrare gli intrinseci; punti misurati sul
pavimento consentono poi di ricostruire la geometria della scena.

**Vantaggi**

- metodologia standard e documentabile;
- buona accuratezza con camera fissa;
- utile anche per correggere distorsioni ottiche.

**Svantaggi**

- richiede una fase di calibrazione accurata;
- la validita decade quando cambia la posa della camera;
- piu laboriosa dell'annotazione temporale.

### Pose estimation e vincoli antropometrici

Un modello di pose stima articolazioni come spalle, anche e caviglie. Le
proporzioni corporee possono migliorare la stima rispetto alla sola bounding
box.

**Vantaggi**

- gestisce meglio alcune variazioni di posa;
- consente controlli di visibilita e orientamento;
- puo separare persone sovrapposte.

**Svantaggi**

- introduce un ulteriore modello e quindi latenza, energia e memoria;
- resta basato su assunzioni antropometriche;
- puo fallire con PPE, occlusioni o persone molto piccole.

Non e consigliato nel percorso locale real-time attuale.

### Monocular depth estimation

Una rete di depth produce una mappa di profondita da una singola immagine.

**Vantaggi**

- non richiede marker o una camera stereo;
- fornisce informazioni per l'intera scena;
- potenzialmente utile sul server remoto.

**Svantaggi**

- costo computazionale elevato sul telefono;
- spesso restituisce profondita relativa, non metrica;
- dominio industriale, superfici e illuminazione possono introdurre bias;
- aggiunge un'altra rete da validare e mantenere.

E piu adatta al server o ad analisi offline che al percorso mobile sotto 200 ms.

### Stereo, ToF, LiDAR o API di depth del dispositivo

La profondita viene misurata tramite sensori dedicati o fusione multi-camera.

**Vantaggi**

- misura piu diretta e potenzialmente metrica;
- minore dipendenza dall'altezza o dalla posa della persona;
- alcune piattaforme espongono API hardware ottimizzate.

**Svantaggi**

- disponibilita fortemente dipendente dal dispositivo;
- portata e precisione possono degradare all'aperto;
- riduce la portabilita dell'applicazione;
- accesso e frequenza del sensore possono essere limitati.

### UWB o tag radio indossabile

Un tag sull'operatore puo essere localizzato rispetto al telefono o ad anchor
fissi.

**Vantaggi**

- distanza indipendente dalla qualita visiva;
- potenzialmente accurata e robusta alle occlusioni;
- utile come ground truth sperimentale.

**Svantaggi**

- richiede hardware e infrastruttura dedicati;
- non misura la distanza di persone non equipaggiate;
- aumenta costo e complessita del sistema.

## 7. Raccomandazione

Per l'algoritmo di offloading conviene usare la scala apparente della persona e
dei PPE come feature primaria e la distanza calibrata come feature derivata e
interpretabile. Per esperimenti futuri piu rigorosi, marker ArUco/AprilTag o una
calibrazione del piano di terra possono fornire una ground truth migliore senza
aggiungere latenza al percorso mobile. Reti di depth e pose estimation possono
essere studiate sul server, ma non sono giustificate nel detector locale con
vincolo end-to-end di 200 ms.
