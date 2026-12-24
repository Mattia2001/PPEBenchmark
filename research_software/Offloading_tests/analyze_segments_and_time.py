"""Run-level operational analysis. No GT, phase inference or policy training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'91_analisi_confronti'/'segments_2026-12-04'
OUT.mkdir(exist_ok=True)
inventory=json.loads((ROOT/'91_analisi_confronti/global_2026-12-04/inventory_and_summary.json').read_text())
segments=[]; ticks=[]; switches=[]; phases=[]; route_exposure=[]; sources=[]
def q(x,p=.5):
    a=pd.to_numeric(x,errors='coerce').dropna()
    return a.quantile(p) if len(a) else np.nan
for r in inventory['records']:
    if any(p!='Missing analysis outputs' for p in r['problems']):
        raise ValueError('Unresolved input: '+r['path'])
    zpath=ROOT/r['path'].replace('\\','/'); folder=zpath.with_name(zpath.stem+'_analysis')
    f=pd.read_csv(folder/'attempts.csv'); d=pd.read_csv(folder/'routing_decisions.csv')
    duration=float(r['metrics']['duration_s'])
    meta={k:r[k] for k in ('network','scenario','strategy','replicate','acquisition_id')}
    sources.append(dict(**meta,zip_sha256=r['sha256'],path=r['path']))
    d['span_s']=np.diff(np.r_[d.t_s.to_numpy(),duration]).clip(0)
    assert d.t_s.is_monotonic_increasing and f.t_s.notna().all()
    assert abs(d.span_s.sum()-(duration-d.t_s.iloc[0]))<1e-6
    d['elapsed_fraction']=d.t_s/duration
    d['third']=np.minimum((d.elapsed_fraction*3).astype(int),2)+1
    d['decile']=np.minimum((d.elapsed_fraction*10).astype(int),9)+1
    f['third']=np.minimum((f.t_s/duration*3).fillna(0).astype(int),2)+1
    for third in (0,1,2,3):
        df=d if third==0 else d[d.third==third]
        ff=f if third==0 else f[f.third==third]
        window=duration if third==0 else duration/3
        for route in ('LOCAL','REMOTE'):
            left=0 if third==0 else (third-1)*duration/3
            right=duration if third==0 else third*duration/3
            overlap=(np.minimum(d.t_s+d.span_s,right)-np.maximum(d.t_s,left)).clip(lower=0)
            exposure=float(overlap[d.route==route].sum())
            assert 0 <= exposure <= window+1e-6
            route_exposure.append(dict(**meta,third=third,route=route,route_seconds=exposure,
                time_fraction=exposure/window,decision_count=int((df.route==route).sum())))
            part=ff[ff.segment==route]; success=part[part.outcome=='SUCCESS']
            segments.append(dict(**meta,third=third,segment=route,attempts=len(part),successes=len(success),
                failures=int((~part.outcome.isin(['SUCCESS','CANCELLED'])).sum()),
                cancellations=int((part.outcome=='CANCELLED').sum()),
                success_per_session_s=len(success)/window,
                success_per_selected_route_s=len(success)/exposure if exposure>0 else np.nan,
                publication_p50_ms=q(success.publication_ms),publication_p95_ms=q(success.publication_ms,.95),
                rtt_p50_ms=q(success.round_trip_ms),rtt_p95_ms=q(success.round_trip_ms,.95),
                server_p50_ms=q(success.server_ms),lk_catchup_p50_ms=q(success.lk_catchup_ms),
                encoded_bytes_p50=q(success.encoded_bytes),route_seconds=exposure))
        # Source segment is the already-visible result, not the route requested now.
        for source in ('LOCAL','REMOTE'):
            ss=df[(df.source_segment==source)&df.visible_result_available.eq(True)]
            ticks.append(dict(**meta,third=third,source_segment=source,n=len(ss),
                source_age_p50_ms=q(ss.source_age_ms),source_age_p95_ms=q(ss.source_age_ms,.95),
                lk_applied_fraction=ss.visible_lk_applied.eq(True).mean() if len(ss) else np.nan,
                no_person_detection_fraction=ss.person_area_visible.isna().mean() if len(ss) else np.nan))
    # A trailing lack of person boxes is merely a flag for visual review.
    detected=d.person_area_visible.notna()
    last=float(d.loc[detected,'t_s'].max()) if detected.any() else np.nan
    tail=d[d.t_s>last] if np.isfinite(last) else d.iloc[0:0]
    phases.append(dict(**meta,duration_s=duration,last_person_box_s=last,
        trailing_no_person_box_s=duration-float(tail.t_s.iloc[0]) if len(tail) else 0,
        trailing_samples=len(tail),p_remote_tail_mean=tail.p_remote.mean(),
        p_remote_with_person_box_mean=d.loc[detected,'p_remote'].mean(),
        p_remote_without_person_box_mean=d.loc[~detected,'p_remote'].mean(),
        visual_phase_review='PENDING',outbound_end_s='',return_start_s='',operator_exit_s=''))
    change=d.route.ne(d.route.shift()); change.iloc[0]=False
    for i in np.flatnonzero(change):
        x=d.iloc[i]
        switches.append(dict(**meta,t_s=x.t_s,elapsed_fraction=x.elapsed_fraction,
            previous_route=d.iloc[i-1].route,route=x.route,p_remote=x.p_remote,
            person_area=x.person_area_visible,no_person_box=pd.isna(x.person_area_visible)))
    # Raw decision timeline retained for plotting only, not treated as independent replicates.
    for k,v in meta.items(): d[k]=v
    r['_timeline']=d

tables={'attempt_segments':pd.DataFrame(segments),'visible_source_segments':pd.DataFrame(ticks),
        'route_exposure':pd.DataFrame(route_exposure),'switch_events':pd.DataFrame(switches),
        'phase_review_template':pd.DataFrame(phases)}
for name,t in tables.items():
    target=OUT/(name+'.csv')
    if name!='phase_review_template' or not target.exists(): t.to_csv(target,index=False)
(OUT/'sources.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
agg=[]
for name,t in tables.items():
    if name not in ('attempt_segments','visible_source_segments','route_exposure'):continue
    cols=['network','scenario','strategy','third']+[{'attempt_segments':'segment','visible_source_segments':'source_segment','route_exposure':'route'}[name]]
    fields=[c for c in t.select_dtypes(include=np.number).columns if c not in cols]
    grouped=t.groupby(cols,dropna=False)[fields].agg(['count','mean','std','min','max'])
    grouped.to_csv(OUT/(name+'_by_group.csv'))

# Each route trace retains its own run time; x-axis normalization does not align physical distance.
for network,scenarios in [('01_wifi_lan',['S1','S2','S3']),('02_5g_smartvpn',['S1','S2'])]:
    for scenario in scenarios:
        rr=[r for r in inventory['records'] if r['network']==network and r['scenario']==scenario and r['strategy']=='adaptive_lk']
        fig,axes=plt.subplots(3,2,figsize=(13,8),sharex=True)
        for row,r in enumerate(sorted(rr,key=lambda r:r['replicate'])):
            d=r['_timeline']; x=100*d.elapsed_fraction
            axes[row,0].step(x,d.route.map({'LOCAL':0,'REMOTE':1}),where='post',label='Executed route')
            axes[row,0].plot(x,d.p_remote,color='tab:orange',alpha=.7,label='P(REMOTE)')
            axes[row,0].set_yticks([0,1],['LOCAL / 0','REMOTE / 1'])
            axes[row,0].set_ylim(-.12,1.12); axes[row,0].set_ylabel(r['replicate'])
            axes[row,1].plot(x,d.person_area_visible,color='tab:green',label='Visible person area')
            absent=d.person_area_visible.isna()
            axes[row,1].scatter(x[absent],np.zeros(absent.sum()),marker='x',color='tab:red',s=14,label='No person box (not GT absence)')
            for ax in axes[row]:
                ax.axvline(100/3,color='grey',ls=':',alpha=.5);ax.axvline(200/3,color='grey',ls=':',alpha=.5);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8)
        axes[0,1].set_title('Person-box area / image area')
        for ax in axes[-1]:ax.set_xlabel('Elapsed session time [%]; thirds are not motion phases')
        fig.suptitle(f'{network[3:]} / {scenario}: adaptive policy across three runs')
        fig.tight_layout();fig.savefig(OUT/f'policy_{network}_{scenario}.png',dpi=150);plt.close(fig)

full=tables['attempt_segments'].query('third == 0')
vis=tables['visible_source_segments'].query('third == 0')
lines=['# Approfondimento per segmento e tempo — 4 dicembre 2026','',
 '48 acquisizioni; statistiche prima calcolate per run, poi mediate con uguale peso fra repliche.',
 'Third=0 significa intera sessione. Third=1/2/3 indica terzi cronologici uguali, NON fasi fisiche certificate.',
 'Le vere fasi di movimento e uscita devono essere verificate nel phase_review_template.csv.', '',
 '## Segmenti eseguiti: media delle mediane e P95 per run','',
 '| Rete | Scenario | Strategia | Segmento | n run con successi | Mediana pubblicazione ms | P95 pubblicazione ms |',
 '|---|---|---|---|---:|---:|---:|']
for key,g in full.groupby(['network','scenario','strategy','segment']):
    g=g[g.successes>0]
    if len(g):lines.append('| '+' | '.join(list(key)+[str(len(g)),f'{g.publication_p50_ms.mean():.1f}',f'{g.publication_p95_ms.mean():.1f}'])+' |')
lines+=['','## Risultati già visibili: solo sorgenti remote','',
 '| Rete | Scenario | Strategia | Età mediana ms | LK applicato ai campioni con sorgente remota |','|---|---|---|---:|---:|']
for key,g in vis.query("source_segment == 'REMOTE' and n > 0").groupby(['network','scenario','strategy']):
    lines.append('| '+' | '.join(list(key)+[f'{g.source_age_p50_ms.mean():.1f}',f'{100*g.lk_applied_fraction.mean():.1f}%'])+' |')
lines+=['','## Tratti cronologici: quota di tempo con REMOTE selezionato','',
 '| Rete | Scenario | Primo terzo | Terzo centrale | Ultimo terzo |',
 '|---|---|---:|---:|---:|']
e=tables['route_exposure'].query("route == 'REMOTE' and strategy == 'adaptive_lk' and third > 0")
for key,g in e.groupby(['network','scenario']):
    bythird=g.groupby('third').time_fraction.mean()
    lines.append('| '+' | '.join(list(key)+[f'{100*bythird.get(i,np.nan):.1f}%' for i in (1,2,3)])+' |')
lines+=['','## Definizioni e limiti','',
 '- publication_ms: ammissione fino alla pubblicazione del risultato del tentativo riuscito; non include campioni falliti.',
 '- source_age_ms: età della sorgente del risultato già visibile. Il tracking non azzera il timestamp sorgente.',
 '- route exposure: durata di mantenimento della scelta fino al tick successivo, ultimo tick fino allo stop. Prima del primo tick non attribuita.',
 '- success_per_selected_route_s può includere risposte pendenti o supporto locale mentre è selezionato REMOTE: non è un benchmark isolato del backend.',
 '- Le mediane dei segmenti non possono essere mediate per ricostruire la mediana dell’intera sessione.',
 '- No person box non prova assenza di persona. Nessun campione eliminato automaticamente e nessun giudizio di correttezza della policy senza GT.',
 '- LK rate usa il denominatore dei soli tick con risultato visibile di sorgente REMOTE, non tutti i tick; resta un indicatore di applicabilità, non qualità.',
 '- Metriche per terzo temporale descrittive, con traiettorie e durate diverse: non sono confronti a distanza uguale.',
 '- Latenza aggiunta LK e CPU sono associate al tentativo pubblicato; non includono necessariamente tutti i tick del tracker.',
 '- Nessuna attribuzione causale del comportamento di rete; nessuna stima di accuratezza prima del GT.', '']
(OUT/'SEGMENT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print('Saved',OUT)
print('switches',len(switches),'trailing review',sum(p['trailing_samples']>0 for p in phases))
