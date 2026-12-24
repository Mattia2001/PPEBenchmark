# %% [markdown]
# # Analisi acquisizioni adaptive — export Android schema 12
#
# Questo notebook legge ZIP **immutabili** prodotti dall'app. Funziona anche con
# baseline statiche schema 10/11, ma i grafici della policy e i JPEG allineati
# richiedono lo schema 12. Non riaddestra l'agente e non accede ai video sigillati.
#
# Le metriche operative (latenza, richieste, energia, rete) non misurano da sole
# la qualità di riconoscimento. Macro-F1@IoU 0,5 è disponibile **solo** dopo
# annotazione manuale delle immagini campionate. L'unità statistica per un
# confronto tra strategie è la run/replica, non il singolo frame.

# %% [markdown]
# ## 1. Select acquisition ZIP files
#
# Enter the path to one original ZIP (or several paths for a descriptive
# comparison). Each ZIP stays unchanged; its CSV/figure results are saved in a
# sibling `<ZIP name>_analysis` directory. No separate scenario field is needed.
#
# Scenario, network and replicate labels are read only from canonical folder
# names (`S1`/`S2`/`S3`, `wifi_lan`/`5g_smartvpn`/`5g_wireguard`, `rep_NN`).
# Otherwise, the ZIP stem is used as a unique, ungrouped scenario label. A
# shared label does not prove equal lighting, trajectory or distance.

# %%
ZIP_FILES = [
    # r"/mnt/c/Users/matti/.../EXP_....zip",
]
SAVE_FIGURES = True
ENABLE_ANNOTATED_QUALITY = True  # Visible snapshot vs same-tick JPEG; see alignment audit.

# %%
from pathlib import Path
import os
import sys
import json
import hashlib
import re
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from IPython.display import display

NOTEBOOK_DIR = Path.cwd()
if not (NOTEBOOK_DIR / "adaptive_field_analysis.py").is_file():
    # Quando il kernel parte dalla root del progetto.
    NOTEBOOK_DIR = NOTEBOOK_DIR / "Offloading_tests"
if not (NOTEBOOK_DIR / "adaptive_field_analysis.py").is_file():
    raise FileNotFoundError("Avvia il notebook dalla cartella Offloading_tests o dalla root del progetto")
sys.path.insert(0, str(NOTEBOOK_DIR))
from adaptive_field_analysis import (load_run, frame_table, decision_table, run_metrics,
    comparison_warnings, annotation_template, score_annotations, image_for_decision)

# Test/batch override; the interactive notebook has only one input: ZIP_FILES.
if os.environ.get("PPE_ANALYSIS_ZIPS_JSON"):
    ZIP_FILES = json.loads(os.environ["PPE_ANALYSIS_ZIPS_JSON"])
if not ZIP_FILES:
    raise ValueError("Enter at least one explicit ZIP path in ZIP_FILES")

def zip_spec(file):
    path = Path(file).expanduser().resolve()
    parts = [part.lower() for part in path.parts]
    scenario = next((part[:2].upper() for part in parts if re.match(r"^s[123](?:_|$)", part)), path.stem)
    link = next((label for label in ("wifi_lan", "5g_smartvpn", "5g_wireguard")
                 if label in parts), "unspecified")
    replicate = next((part[4:] for part in parts if re.fullmatch(r"rep_[0-9]+", part)), "01")
    return {"path": path, "scenario": scenario, "link": link, "replicate": replicate}

runs = [load_run(zip_spec(file)) for file in ZIP_FILES]
if len({run.path for run in runs}) != len(runs):
    raise ValueError("The same ZIP is listed more than once")
OUTPUT_ROOT = runs[0].path.parent / f"{runs[0].path.stem}_analysis"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print("Archivi letti senza modificarli:")
for run in runs:
    print(run.key, run.strategy, run.scenario, run.link, run.replicate,
          "schema", run.metadata["schemaVersion"], "decisioni", len(run.decisions))

# %% [markdown]
# ## 2. Audit minimo e tabelle per run
#
# Ogni `frames.jsonl` descrive tentativi **ammessi**, non tutti i frame camera.
# `routing_decisions.jsonl` registra i tick dello scheduler, inclusi quelli
# senza nuova richiesta perché il backend è occupato. Il primo tick adaptive
# è LOCAL forzato. Le immagini sono del callback corrente, mentre
# `visibleDetections` descrive il risultato precedente già a display.

# %%
tables = {}
rows = []
for run in runs:
    frames = frame_table(run)
    decisions = decision_table(run)
    run_dir = run.path.parent / f"{run.path.stem}_analysis"
    run_dir.mkdir(exist_ok=True)
    frames.to_csv(run_dir / "attempts.csv", index=False)
    decisions.to_csv(run_dir / "routing_decisions.csv", index=False)
    tables[run.key] = (frames, decisions, run_dir)
    row = run_metrics(run, frames, decisions)
    pd.DataFrame([row]).to_csv(run_dir / "run_metrics.csv", index=False)
    rows.append(row)
metrics = pd.DataFrame(rows)
if len(runs) > 1:
    metrics.to_csv(OUTPUT_ROOT / "selected_runs_metrics.csv", index=False)
warnings = comparison_warnings(metrics)
for run in runs:
    frames, decisions, _ = tables[run.key]
    if run.metadata["configuration"].get("adaptiveExploratory", False):
        warnings.append(f"{run.key}: exploratory adaptive configuration; exclude from the official matched comparison")
    if run.metadata["schemaVersion"] == 12:
        if len(decisions) < max(1, run.duration_s * .75):
            warnings.append(f"{run.key}: <0,75 decisioni/s; controllare callback o durata")
        if len(decisions) and decisions.imageReference.isna().any():
            warnings.append(f"{run.key}: {int(decisions.imageReference.isna().sum())} JPEG non disponibili")
    if frames.empty:
        warnings.append(f"{run.key}: nessun tentativo ammesso")
    elif (frames.outcome != "SUCCESS").any():
        warnings.append(f"{run.key}: {int((frames.outcome != 'SUCCESS').sum())} tentativi non riusciti")
print("Audit:", "nessun rilievo automatico" if not warnings else "\n- " + "\n- ".join(warnings))
display(metrics[["run", "scenario", "link", "replicate", "strategy", "success_fps",
                 "remote_route_fraction", "switches", "publication_ms_median",
                 "publication_ms_p95", "remote_rtt_ms_median", "visible_source_age_ms_median",
                 "capture_ms_median", "whole_device_mwh"]])

# %% [markdown]
# ## 3. Policy over time: route, probability and person area
#
# `person_area_observation` è la feature usata dalla policy (fonte causale già
# visibile); `person_area_visible` viene dai box mostrati. La differenza è utile
# per scovare disallineamenti. L'assenza di box non equivale a persona piccola.
# Le ascisse sono secondi monotoni dall'inizio effettivo della sessione, non
# il timestamp camera (timebase non verificata).

# %%
focus = runs[0]
f, d, focus_dir = tables[focus.key]
if d.empty:
    print("Questa run storica non ha registro decisioni: grafico policy non disponibile.")
else:
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.2]})
    route = d.route.map({"LOCAL": 0, "REMOTE": 1})
    axes[0].step(d.t_s, route, where="post", color="tab:blue", lw=2, label="Executed route")
    axes[0].set_yticks([0, 1], ["LOCAL", "REMOTE"])
    axes[0].set_ylim(-.15, 1.15)
    p_axis = axes[0].twinx()
    p_axis.plot(d.t_s, d.p_remote, ".-", color="tab:orange", alpha=.75, label="P(REMOTE)")
    p_axis.set_ylim(0, 1)
    p_axis.set_ylabel("P(REMOTE)")
    axes[0].set_title(
        f"Run {focus.metadata['acquisitionId']} · Network: {focus.link} · "
        f"Strategy: {focus.strategy.replace('REINFORCEMENT_LEARNING', 'ADAPTIVE')}"
    )
    axes[1].plot(d.t_s, d.person_area_observation, ".-", label="Person area in observation (21 features)")
    axes[1].plot(d.t_s, d.person_area_visible, "--", alpha=.6, label="Visible person-box area")
    axes[1].set_ylabel("Person area / image")
    axes[1].legend(loc="best")
    axes[2].plot(d.t_s, d.source_age_ms, ".-", label="Visible result age (from admission)")
    raw = d.visible_result_available & d.visible_lk_applied.eq(False)
    axes[2].scatter(d.loc[raw, "t_s"], d.loc[raw, "source_age_ms"],
                    marker="x", color="tab:red", label="LK not applied", zorder=4)
    axes[2].set_ylabel("Age of information [ms]")
    axes[2].legend(loc="best")
    colors = f.segment.map({"LOCAL": "tab:green", "REMOTE": "tab:purple"})
    axes[3].scatter(f.t_s, f.publication_ms, c=colors, alpha=.6, s=18)
    failed = f.outcome != "SUCCESS"
    axes[3].scatter(f.loc[failed, "t_s"], f.loc[failed, "attempt_ms"],
                    marker="x", color="tab:red", label="Unsuccessful attempt")
    axes[3].set_ylabel("Admission to publication [ms]")
    axes[3].set_xlabel("Time since session start [s]")
    axes[3].legend(handles=[plt.Line2D([], [], color="tab:green", marker="o", linestyle="", label="LOCAL"),
                            plt.Line2D([], [], color="tab:purple", marker="o", linestyle="", label="REMOTE"),
                            plt.Line2D([], [], color="tab:red", marker="x", linestyle="", label="Unsuccessful")],
                   loc="best")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    if SAVE_FIGURES:
        fig.savefig(focus_dir / "policy_timeline.png", dpi=170, bbox_inches="tight")
        fig.savefig(focus_dir / "policy_timeline.svg", bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 4. KPI operativi e confronto con le baseline
#
# `remote_route_fraction` è la quota di decisioni REMOTE, non la quota di
# frame camera né di richieste HTTP. `successful_remote_payload_mib` esclude
# errori, header, VPN e retransmission. La latenza è **ammissione → pubblicazione
# nell'app**, non fino ai fotoni dello schermo. L'energia è dell'intero telefono
# e appare solo se i campioni indipendenti mostrano scarica continua senza cavo.
# Nessun test statistico sui frame: per incertezza servono repliche indipendenti.

# %%
fields = ["success_fps", "success_fraction", "remote_route_fraction", "switches",
          "remote_attempts_per_min", "publication_ms_median", "publication_ms_p95",
          "remote_rtt_ms_median", "visible_source_age_ms_median",
          "successful_remote_payload_mib", "whole_device_mwh", "cpu_pct_median",
          "ram_mib_median", "battery_temp_c_median", "thermal_headroom_median",
          "uplink_kbps_median", "downlink_kbps_median"]
display(metrics[["scenario", "link", "replicate", "strategy"] + fields])
compatible = metrics.loc[[not row.adaptive_exploratory and
                          not any(w.startswith(f"{row.scenario}/{row.link}:") for w in warnings)
                          for row in metrics.itertuples()]]
if len(compatible) < len(metrics):
    print("Gruppi con configurazioni/durate discordanti esclusi dalle medie e dai grafici comparativi.")
grouped = compatible.groupby(["scenario", "link", "strategy"], dropna=False)[fields].agg(["count", "mean", "std"])
grouped.to_csv(OUTPUT_ROOT / "comparison_by_scenario_link_strategy.csv")
display(grouped)
for (scenario, link), group in metrics.groupby(["scenario", "link"]):
    if len(group) < 2 or group.adaptive_exploratory.any() or any(w.startswith(f"{scenario}/{link}:") for w in warnings):
        continue
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    label = group.strategy.str.replace("REINFORCEMENT_LEARNING", "ADAPTIVE", regex=False) + " · rep " + group.replicate
    for ax, field, title in zip(axes.flat,
                                ["success_fps", "publication_ms_p95", "remote_route_fraction", "whole_device_mwh"],
                                ["Successful attempts/s", "Publication P95 [ms]", "REMOTE decision fraction", "Whole-device energy [mWh]"]):
        ax.barh(label, group[field], color="tab:blue")
        ax.set_title(title)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle(f"{scenario} · {link} — each bar is an independent run")
    fig.tight_layout()
    if SAVE_FIGURES:
        safe = f"{scenario}_{link}".replace("/", "_")
        fig.savefig(OUTPUT_ROOT / f"comparison_{safe}.png", dpi=170, bbox_inches="tight")
    plt.show()

# Risorse della run scelta: snapshot per tentativo, campioni batteria indipendenti.
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
if not f.empty:
    axes[0, 0].plot(f.t_s, f.cpu_pct, ".", color="tab:blue", alpha=.5)
    axes[0, 0].set_ylabel("Process CPU [%]", color="tab:blue")
    ram_axis = axes[0, 0].twinx()
    ram_axis.plot(f.t_s, f.ram_mib, ".", color="tab:orange", alpha=.5)
    ram_axis.set_ylabel("Java heap [MiB]", color="tab:orange")
    axes[0, 1].plot(f.t_s, f.uplink_kbps, ".", alpha=.5, label="uplink UID [kbit/s]")
    axes[0, 1].plot(f.t_s, f.downlink_kbps, ".", alpha=.5, label="downlink UID [kbit/s]")
    axes[0, 1].legend(loc="best")
    axes[1, 0].plot(f.t_s, f.battery_temp_c, ".", color="tab:red", alpha=.5)
    axes[1, 0].set_ylabel("Battery temperature [°C]", color="tab:red")
    headroom_axis = axes[1, 0].twinx()
    headroom_axis.plot(f.t_s, f.thermal_headroom, ".", color="tab:green", alpha=.5)
    headroom_axis.set_ylabel("Thermal headroom", color="tab:green")
    remote_payload = f.encoded_bytes.where((f.segment == "REMOTE") & (f.outcome == "SUCCESS"), 0)
    axes[1, 1].step(f.t_s, remote_payload.fillna(0).cumsum()/2**20,
                    where="post", label="Successful REMOTE JPEG payload [MiB]")
    axes[1, 1].legend(loc="best")
for ax in axes.flat:
    ax.grid(alpha=.2)
    ax.set_xlabel("Time since session start [s]")
fig.suptitle("Resources: attempt-associated samples, not independent frame measurements")
fig.tight_layout()
if SAVE_FIGURES:
    fig.savefig(focus_dir / "resources_timeline.png", dpi=170, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Ground truth opzionale sui JPEG campionati
#
# Il template CSV viene generato nella cartella `<ZIP name>_analysis` accanto
# allo ZIP ma **non compilato automaticamente**. Si può annotare in seguito e
# rieseguire il notebook: il template esistente non viene sovrascritto. Mettere
# `annotated=true` solo dopo aver ispezionato il JPEG. Le coordinate dei box GT
# sono normalizzate `x1,y1,x2,y2` (0–1); aggiungere una riga per ogni oggetto.
# Una riga con `annotated=true` e classe vuota significa assenza verificata di
# tutte le quattro classi. Eliminare quella riga se si aggiungono box.
#
# Il punteggio è macro-F1 **per immagine** sulle 4 classi `person, helmet,
# safety_vest, gloves` con IoU ≥0,5, come nel simulatore (assenza corretta = 1).
# Precision e recall per classe sono calcolati separatamente da TP/FP/FN
# aggregati sulle immagini annotate, non sono la reward simulata. Un risultato non ancora visibile
# (`visibleDetections=null`) è escluso dalla F1, **non** contato come negativo
# corretto. Confrontare qualità fra strategie solo su immagini/istanti
# corrispondenti o su un piano di campionamento e annotazione bilanciato.

# %%
for run in runs:
    _, decisions, out = tables[run.key]
    if decisions.empty:
        continue
    template_path = out / "annotation_template.csv"
    if not template_path.exists():
        annotation_template(run).to_csv(template_path, index=False)
    print(run.key, "template:", template_path)
quality_tables = []
annotation_paths = {}
if not ENABLE_ANNOTATED_QUALITY:
    print('Annotated quality disabled by configuration.')
for run in runs:
    annotation_path = tables[run.key][2] / "annotation_template.csv"
    if not ENABLE_ANNOTATED_QUALITY or not annotation_path.is_file():
        continue
    annotation_paths[run.key] = annotation_path
    scored = score_annotations(run, annotation_path)
    if not scored.empty:
        scored.to_csv(tables[run.key][2] / "annotated_visible_quality.csv", index=False)
        quality_tables.append(scored)
if quality_tables:
    quality = pd.concat(quality_tables, ignore_index=True)
    quality_summary = quality.groupby("run")[["macro_f1", "f1_gloves"]].agg(["count", "mean", "std"])
    quality_summary.to_csv(OUTPUT_ROOT / "annotated_quality_summary.csv")
    display(quality_summary)
    class_rows = []
    for run_key, group in quality.groupby("run"):
        for name in ("person", "helmet", "safety_vest", "gloves"):
            tp, fp, fn = (int(group[f"{prefix}_{name}"].sum()) for prefix in ("tp", "fp", "fn"))
            class_rows.append({"run": run_key, "class": name, "annotated_images": len(group),
                "tp": tp, "fp": fp, "fn": fn,
                "precision": tp/(tp+fp) if tp+fp else np.nan,
                "recall": tp/(tp+fn) if tp+fn else np.nan,
                "mean_image_f1": group[f"f1_{name}"].mean()})
    class_quality = pd.DataFrame(class_rows)
    class_quality.to_csv(OUTPUT_ROOT / "annotated_quality_by_class.csv", index=False)
    display(class_quality)
else:
    print("Nessuna annotazione compilata: precision, recall, macro-F1 e reward NON sono stimabili.")

# %% [markdown]
# ## 6. Controllo visivo dell'allineamento dei box
#
# Tre campioni della run scelta, con i box visibili sovrapposti alla camera
# corrente. È un audit dell'orientamento/coordinate, non un punteggio GT.
# Se i box sono sistematicamente ruotati o scalati rispetto al JPEG, fermare
# l'analisi qualità e correggere il contratto geometrico dell'export.

# %%
available = d.loc[d.imageReference.notna(), "sampleIndex"].tolist() if not d.empty else []
if available:
    indexes = sorted({available[0], available[len(available)//2], available[-1]})
    fig, axes = plt.subplots(1, len(indexes), figsize=(5*len(indexes), 5))
    axes = np.atleast_1d(axes)
    for ax, index in zip(axes, indexes):
        image, row = image_for_decision(focus, index)
        ax.imshow(image)
        for box in row.get("visibleDetections") or []:
            b = box["boxNormalized"]
            ax.add_patch(Rectangle((b["x"]*image.width, b["y"]*image.height),
                                   b["width"]*image.width, b["height"]*image.height,
                                   fill=False, edgecolor="lime" if box["className"] == "person" else "yellow", lw=1.5))
        ax.set_title(f"#{index} {row['route']} · {row.get('visibleSourceAdmissionAgeMs')} ms")
        ax.axis("off")
    fig.tight_layout()
    if SAVE_FIGURES:
        fig.savefig(focus_dir / "alignment_contact_sheet.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    print("Nessun JPEG decisionale disponibile per la run scelta.")

# %% [markdown]
# ## 7. Manifest dei risultati
#
# Le tabelle e le figure derivate sono salvate accanto a ogni ZIP, nella
# cartella `<ZIP name>_analysis`. Lo ZIP originale non viene modificato.
# Annotare nel protocollo eventuali
# warm-up, persone fuori inquadratura, cambio rete, traiettorie incomplete e
# problemi di allineamento: il notebook non può dedurli dai soli log.

# %%
manifest = {"source_archives": [{"path": str(run.path), "sha256": run.sha256,
                                 "acquisitionId": run.metadata["acquisitionId"],
                                 "schemaVersion": run.metadata["schemaVersion"]} for run in runs],
            "analysis_sources_sha256": {name: hashlib.sha256((NOTEBOOK_DIR / name).read_bytes()).hexdigest()
                for name in ("adaptive_field_analysis.py", "adaptive_field_analysis_source.py")},
            "annotation_csvs_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in annotation_paths.values()},
            "audit_warnings": warnings,
            "quality_scored": bool(quality_tables),
            "definitions": {"decision_fraction": "REMOTE decisions / all logged decision ticks",
                            "publication_ms": "admission to application-result publication, successes only",
                            "energy": "whole-device unplugged discharge, no idle subtraction"}}
(OUTPUT_ROOT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print("Risultati:", OUTPUT_ROOT)
