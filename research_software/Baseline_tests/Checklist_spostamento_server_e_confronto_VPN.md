# Spostamento server PPE e confronto della connettività

Preparata il 12 ottobre 2026. Documento operativo: i comandi non sono stati eseguiti sul server.

Obiettivo: confrontare switch LAN e collegamento diretto a una porta LAN del gateway, mantenendo identici applicazione, modello, VPN e configurazione dei frame. Solo successivamente confrontare protocolli VPN differenti.

## 1. Accordi e informazioni prima della visita

- [ ] Concordare con Idrotek la finestra di indisponibilità: spegnere VAIDIO interrompe anche eventuali applicativi diversi dal progetto PPE.
- [ ] Identificare modello e firmware del Vigor, switch e porta attuale del server.
- [ ] Chiedere una porta **LAN**, nella stessa VLAN/sottorete del server, con velocità adeguata. Non usare la porta WAN e non cambiare configurazione del gateway autonomamente.
- [ ] Confermare che `192.168.2.126` rimanga assegnato allo stesso server e non sia in conflitto: annotare se è statico o assegnato tramite prenotazione DHCP.
- [ ] Confermare gateway, maschera, regole VPN e raggiungibilità SSH dalla nuova porta. `192.168.2.1` è il gateway ipotizzato, da verificare.
- [ ] Chiedere se esistono limiti di banda/QoS per utente VPN, collegamenti saturi o errori sulle porte. Fotografare/annotare cavi e porte originali.
- [ ] Preparare accesso fisico con monitor/tastiera o assistenza locale per recuperare la connessione se SSH non torna disponibile.
- [ ] Verificare con Idrotek come riavviare eventuali servizi non PPE dopo lo spegnimento.
- [ ] Se basta cambiare il cavo senza muovere il computer, concordare un semplice ricablaggio: lo spegnimento del sistema non è normalmente necessario per cambiare una connessione Ethernet. La procedura seguente copre lo spostamento fisico completo.

Non eseguire aggiornamenti Git, rebuild, aggiornamenti driver o modifiche VPN durante questo confronto: cambierebbero altre variabili.

## 2. Richiesta VPN da avviare in parallelo

La presenza di un protocollo nell'app SmartVPN conferma il supporto del client, non quello del router né l'abilitazione del proprio account.

| Opzione | Utilità per il confronto | Cosa chiedere all'amministratore |
| --- | --- | --- |
| WireGuard | Prima alternativa da valutare; tunnel su UDP | Supporto del modello/firmware, peer dedicato al Motorola e profilo con endpoint, chiavi e rotte |
| OpenVPN UDP | Alternativa valida se disponibile prima di WireGuard | Servizio UDP abilitato, profilo/certificati e autorizzazione alla rete del server |
| IKEv2/IPsec | Ulteriore alternativa plausibile; prestazioni dipendono anche dall'accelerazione del gateway | Compatibilità e configurazione autenticata per Android, accesso alla stessa sottorete |
| SSL attuale | Riferimento sperimentale funzionante | Conservare il profilo esistente |
| OpenVPN TCP | Non è la prima alternativa per verificare i benefici di un tunnel UDP | Eventualmente usarlo come confronto successivo |
| EasyVPN AutoMode | Comodo per l'accesso, meno adatto a un confronto riproducibile se il protocollo cambia | Identificare e registrare il protocollo realmente negoziato |

Importare un profilo WireGuard è normale: cambiare soltanto il campo Type del profilo SSL non converte il tunnel. Creare un profilo separato, fornito/configurato con l'amministratore, conservando quello funzionante. Non inserire chiavi private, password o profili completi negli artifact di test o in Git.

Non è garantito che WireGuard sia più veloce di IKEv2 o OpenVPN UDP sul dispositivo aziendale: misurare a parità di percorso e payload. L'ordine sopra è una priorità di verifica, non una graduatoria certa delle prestazioni.

## 3. Riferimento prima dello spostamento

- [ ] Motorola nella posizione scelta per entrambe le prove, SIM TIM, Wi-Fi disattivato, VPN SSL attiva.
- [ ] Stessa scena, orientamento, alimentazione del telefono e configurazione: always offload, YOLO26l, `192.168.2.126:8085`, 1080p, JPEG 80. Registrare indicatore radio e orari; il solo indicatore 5G non descrive tutta la connessione radio.
- [ ] Tenere residenti gli stessi modelli e non inviare lavoro ad altri endpoint.
- [ ] Fare una prova di 10 minuti immediatamente prima del cambio e salvare `frames.jsonl`, `metadata.json`, `summary.json` in una cartella `A_switch_SSL_JPEG80`. La prova del 12 ottobre è un riferimento aggiuntivo, ma luogo/orario differenti possono confondere il confronto.
- [ ] Annotare ID esperimento, orario di inizio/fine e selezionare `yolo26l-640` in Grafana. Le metriche GPU/host restano globali.

In Termux, prima e dopo lo spostamento, eseguire gli stessi comandi:

```sh
ping -c 20 192.168.2.126
for route in health v1/status; do
  for i in $(seq 1 15); do
    curl -4 -sS -o /dev/null --connect-timeout 3 --max-time 10 \
      -w "route=$route test=$i http=%{http_code} connect=%{time_connect}s first_byte=%{time_starttransfer}s total=%{time_total}s\n" \
      "http://192.168.2.126:8085/$route"
    sleep 1
  done
done
```

`/health` è più minimale di `/v1/status`, che raccoglie anche lo stato GPU. Curl include il lavoro applicativo e ogni invocazione separata parte con una nuova connessione.

## 4. Inventario prima dello spegnimento — terminale SSH del server

Dal laptop collegato alla rete aziendale o alla VPN:

```powershell
ssh superuser@192.168.2.126
```

Sul server Linux:

```bash
cd /home/superuser/PPERemoteInference
git status --short
git log -1 --oneline
ip -br address
ip route
ip -s link
sudo docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
sudo docker compose ls
nvidia-smi
```

- [ ] Annotare l'interfaccia Ethernet fisica e, se `ethtool` è già disponibile, eseguire `sudo ethtool NOME_INTERFACCIA` sostituendo il nome reale; registrare Speed, Duplex e Link detected.
- [ ] Annotare contatori errori/drop prima e dopo; interessano le differenze, non soltanto i valori accumulati dal boot.
- [ ] Verificare che non ci siano altri lavori da interrompere, backup o copie in corso. Se presenti, coordinare l'arresto prima di procedere.

Creare una cartella privata per inventario e backup delle configurazioni, senza copiare i pesi:

```bash
ppe_move_dir=$(mktemp -d /home/superuser/ppe-relocation-XXXXXXXX)
chmod 700 "$ppe_move_dir"
printf 'Cartella di ripristino: %s\n' "$ppe_move_dir"
git rev-parse HEAD > "$ppe_move_dir/git-commit.txt"
ip -br address > "$ppe_move_dir/ip-before.txt"
ip route > "$ppe_move_dir/routes-before.txt"
sudo docker ps -a > "$ppe_move_dir/containers-before.txt"
sudo docker compose ls > "$ppe_move_dir/compose-before.txt"
tar -czf "$ppe_move_dir/deploy-compose-backup.tgz" -C /home/superuser/PPERemoteInference deploy/compose
```

Il backup può contenere password nei file `.env`: conservarlo nella cartella privata. Annotare il percorso stampato, che servirà dopo il riavvio.

Salvare solo i container **attualmente attivi** dei cinque progetti PPE noti:

```bash
for project in ppe-yolo26n-640 ppe-yolo26n-960 ppe-yolo26s-640 ppe-yolo26m-640 ppe-yolo26l-640; do
  sudo docker ps --filter "label=com.docker.compose.project=$project" --format '{{.Names}}'
done > "$ppe_move_dir/ppe-running-containers.txt"
cat "$ppe_move_dir/ppe-running-containers.txt"
```

- [ ] Verificare l'elenco prima di usarlo. Nella configurazione nota comprende cinque API e cinque servizi di osservabilità (dieci container), se tutti attivi. Non deve contenere applicativi estranei al progetto.
- [ ] Se sono stati aggiunti nuovi progetti, ad esempio YOLO26x, integrare esplicitamente l'inventario dopo averne controllato il nome. Non usare comandi che fermino indiscriminatamente tutti i container della macchina.

## 5. Arresto e spostamento fisico

- [ ] Fermare l'acquisizione Android ed esportare i risultati prima di arrestare i servizi.
- [ ] Terminare richieste dei client e attendere che non ci siano inferenze in corso.

Nella stessa sessione SSH, dopo aver controllato l'elenco:

```bash
while IFS= read -r ppe_container; do
  [ -n "$ppe_container" ] || continue
  sudo docker stop --time 30 "$ppe_container" || break
done < "$ppe_move_dir/ppe-running-containers.txt"
sudo docker ps --format 'table {{.Names}}\t{{.Status}}'
```

Se un arresto fallisce o qualche container PPE rimane attivo, verificare prima di continuare. Non usare `down -v`, `docker system prune` o rimozioni di volumi: i dati Grafana/Prometheus devono restare disponibili.

I servizi hanno `restart: unless-stopped`: quelli fermati esplicitamente richiederanno un avvio esplicito dopo il reboot.

Solo dopo il via libera sugli altri applicativi e pronti allo spostamento:

```bash
sudo shutdown -h now
```

- [ ] La disconnessione SSH è prevista. Attendere fisicamente lo spegnimento completo; non staccare alimentazione mentre il sistema sta ancora arrestando.
- [ ] Etichettare/fotografare il cablaggio e scollegare alimentazione e cavi necessari allo spostamento.
- [ ] Spostare il server spento e sistemarlo con ventilazione adeguata.
- [ ] Collegare Ethernet alla porta LAN concordata del gateway, alimentazione ed eventuale console. Non scollegare collegamenti di altri utenti o la WAN.
- [ ] Accendere il server e attendere l'avvio del sistema e della rete.

## 6. Riconnessione e ripristino

Dal laptop:

```powershell
Test-NetConnection 192.168.2.126 -Port 22
ssh superuser@192.168.2.126
```

Se SSH non risponde, usare la console locale per verificare `ip -br address` e `ip route`, porta/VLAN e assegnazione IP con l'amministratore. Non assegnare arbitrariamente un nuovo IP: i container sono pubblicati su `192.168.2.126`. Un cambio IP richiederebbe aggiornamenti coordinati di configurazioni, endpoint e monitoraggio; non proseguire alla cieca.

Sul server:

```bash
ip -br address
ip route
systemctl is-active docker
nvidia-smi
```

Se Docker non è attivo, verificare `sudo systemctl status docker`; avviarlo con `sudo systemctl start docker` se non ci sono errori da risolvere.

Reimpostare la variabile usando **il percorso reale annotato prima dello spegnimento**:

```bash
ppe_move_dir=/home/superuser/ppe-relocation-SOSTITUIRE_CON_IL_SUFFISSO_REALE
cat "$ppe_move_dir/ppe-running-containers.txt"
```

Se il file non esiste, correggere il percorso prima di proseguire. Ripristinare gli stessi container, immagini, volumi e reti:

```bash
while IFS= read -r ppe_container; do
  [ -n "$ppe_container" ] || continue
  sudo docker start "$ppe_container" || break
done < "$ppe_move_dir/ppe-running-containers.txt"
sudo docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
```

Non serve un rebuild o un nuovo Compose per un semplice spostamento fisico. Se un container manca o non parte, diagnosticare prima con `sudo docker ps -a` e `sudo docker logs --tail 100 NOME_CONTAINER`. Attendere il caricamento dei modelli/warm-up prima del test.

## 7. Verifica funzionale

```bash
for port in 8081 8082 8083 8084 8085; do
  printf '\nPorta %s\n' "$port"
  curl --connect-timeout 3 --max-time 10 -fsS "http://192.168.2.126:$port/v1/status"
  printf '\n'
done
curl -fsS 'http://127.0.0.1:9090/api/v1/targets?state=active' |
python3 -c 'import json,sys; d=json.load(sys.stdin); [print(t["labels"].get("job"), t["labels"].get("model_service","-"), t["health"]) for t in d["data"]["activeTargets"]]'
curl -fsS http://127.0.0.1:3000/api/health
```

- [ ] Cinque API `ready`, input corretto (960 su 8082; 640 sugli altri), identità/hash invariati.
- [ ] Nove target Prometheus `up` nella configurazione attuale, dopo almeno un intervallo di scrape. Investigare eventuali target `down` prima del confronto.
- [ ] Riavviare/verificare gli altri applicativi del server con il loro responsabile.

Dal laptop, aprire il tunnel SSH per Grafana/Prometheus e lasciarlo aperto:

```powershell
ssh -o ExitOnForwardFailure=yes -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 superuser@192.168.2.126
```

Visitare `http://127.0.0.1:3000` e `http://127.0.0.1:9090/targets` nel browser del laptop. Se le porte locali sono già occupate da un precedente tunnel, utilizzare quello esistente o chiuderlo prima di aprirne un altro.

## 8. Prova dopo lo spostamento

- [ ] Tornare nella stessa posizione con il Motorola, Wi-Fi off, stessa SIM e stesso profilo SSL.
- [ ] Verificare `ready` dall'app sullo stesso endpoint 8085 e selezionare always offload/YOLO26l.
- [ ] Eseguire un breve smoke test, separato dalla prova misurata, per verificare invio e ricezione delle detection dopo il riavvio.
- [ ] Ripetere ping e curl della sezione 3.
- [ ] Eseguire 10 minuti con 1080p/JPEG 80 e scena il più possibile uguale. Salvare i tre file in `B_gateway_SSL_JPEG80`.
- [ ] Annotare orari, alimentazione, segnale, eventuali altri carichi e configurazione LAN. Salvare schermate Grafana per lo stesso servizio e intervallo.
- [ ] Se possibile ripetere A/B o usare lo stesso file JPEG in un successivo test controllato: un solo confronto può risentire della rete mobile.

Confrontare successi/timeout (cancellazione allo stop separata), FPS effettivi, byte/frame, E2E mediana/media/P95 dei successi, tempi server e HTTP. Non basarsi soltanto sulla media dei successi, che esclude i timeout.

Un miglioramento suggerisce un problema nel percorso LAN precedente; l'assenza di miglioramento rende meno promettente il solo ricablaggio. Nessuno dei due esiti misura da solo il costo della VPN.

## 9. Eventuale confronto VPN, separato dal ricablaggio

Solo con profilo predisposto dall'amministratore, ripetere sulla stessa topologia la stessa prova con WireGuard oppure OpenVPN UDP/IKEv2. Conservare JPEG, scena, modello e posizione. Annotare il protocollo effettivo: evitare AutoMode per questo confronto se non è verificabile.

Usare cartelle distinte, ad esempio `C_gateway_WireGuard_JPEG80`. Se possibile intercalare SSL–alternativa–SSL per ridurre la confusione con variazioni radio nel tempo. Non modificare contemporaneamente compressione e VPN.

## 10. Ripristino del collegamento precedente, se necessario

- [ ] Se la nuova porta non offre connettività o crea problemi, concordare il ritorno alla porta originale.
- [ ] Se occorre spostare fisicamente il computer, ripetere arresto controllato e spegnimento prima del trasporto.
- [ ] Ripristinare il cablaggio annotato; verificare lo stesso IP e riavviare i container dall'inventario se erano stati fermati.
- [ ] Ripetere SSH, status API e target Prometheus. Registrare l'esito e mantenere gli artifact delle prove, anche fallite.

## Fonti sui protocolli VPN

- [SmartVPN: protocolli supportati dal client Android](https://www.draytek.com/products/smart-vpn-client/)
- [Compatibilità VPN dei router Vigor](https://www.draytek.com/support/supply-list/vpn-router-support-list/)
- [Configurazione WireGuard e importazione del profilo (esempio Windows)](https://www.draytek.com/support/knowledge-base/wireguard-vpn-from-windows-to-vigor-router)
- [EasyVPN e selezione dei protocolli](https://www.draytek.com/support/knowledge-base/easyvpn)
- [WireGuard e trasporto UDP](https://www.wireguard.com/known-limitations/)

I comandi di arresto/ripristino derivano dai file Compose del progetto ispezionati il 12 ottobre 2026. Verificare l'inventario reale sul server prima dell'uso.
