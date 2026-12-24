from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(keepends=True),
    }


cells = [
    markdown(
        """
        # Server model benchmark — YOLO26s/m/l/x on frozen PPE dataset v2

        This Colab pipeline trains and evaluates one server-side YOLO26 architecture
        on the exact frozen `sh17 + pictor_ppe + construction_ppe` v2 contract used
        by YOLO26n. The default candidate is **YOLO26s at 640×640**.

        Change only `MODEL_SCALE` in section 4 to run `m`, `l` or `x`. Run names,
        protocol fingerprints and deployment filenames are derived from the scale,
        so candidates cannot silently overwrite one another. The pipeline supports
        interrupted-run resume, aggregate and source-aware evaluation, frozen-nano
        comparison, qualitative checks, a non-deployment Colab GPU smoke benchmark,
        and versioned `.pt` packaging for `PPERemoteInference`.

        No TFLite conversion or quantization is performed: the server artifact is
        the best PyTorch checkpoint. Actual promotion requires a later benchmark on
        the target RTX 3050; Colab timings are diagnostic only.
        """
    ),
    markdown("## 1. Install the pinned training environment"),
    code(
        """
        %pip install -q ultralytics==8.4.112 pandas pyyaml matplotlib
        """
    ),
    markdown("## 2. Imports, Drive and persistent paths"),
    code(
        """
        from collections import Counter
        from datetime import datetime, timezone
        from pathlib import Path
        import hashlib
        import json
        import math
        import platform
        import shutil
        import subprocess
        import tarfile
        import time
        import zipfile

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import torch
        import ultralytics
        import yaml
        from ultralytics import YOLO

        from google.colab import drive

        DRIVE_MOUNT = Path('/content/drive')
        if not (DRIVE_MOUNT / 'MyDrive').is_dir():
            drive.mount(str(DRIVE_MOUNT))
        else:
            print('Google Drive is already mounted.')

        ROOT = Path('/content')
        DRIVE_ROOT = DRIVE_MOUNT / 'MyDrive' / 'PPEBenchmark'
        DATASET_ROOT = ROOT / 'datasets' / 'processed' / 'sh17_pictor_construction_v2_640'
        DATASET_YAML = DATASET_ROOT / 'dataset.yaml'
        ARCHIVE_DIR = DRIVE_ROOT / 'dataset_v2' / 'datasets'
        ARCHIVE_PATH = ARCHIVE_DIR / 'sh17_pictor_construction_v2_640_v1.tar.gz'
        ARCHIVE_METADATA_PATH = ARCHIVE_DIR / 'sh17_pictor_construction_v2_640_v1.json'
        EXPECTED_ARCHIVE_SHA256 = '10988e8c19b9650d2b8c8b81dcceb941911adae6f3d2cf982c37f2f8cd6656aa'

        print('Ultralytics:', ultralytics.__version__)
        print('PyTorch:', torch.__version__)
        print('Dataset archive:', ARCHIVE_PATH)
        """
    ),
    markdown("## 3. Restore and verify the frozen v2 dataset"),
    code(
        """
        def sha256_file(path: Path) -> str:
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(chunk)
            return digest.hexdigest()


        def safe_extract_tar(archive_path: Path, destination: Path) -> None:
            destination.mkdir(parents=True, exist_ok=True)
            resolved_destination = destination.resolve()
            with tarfile.open(archive_path, mode='r:gz') as archive:
                for member in archive.getmembers():
                    target = (destination / member.name).resolve()
                    assert target == resolved_destination or resolved_destination in target.parents, (
                        f'Unsafe archive member: {member.name}'
                    )
                archive.extractall(destination, filter='data')


        assert ARCHIVE_PATH.is_file(), f'Frozen v2 archive not found: {ARCHIVE_PATH}'
        archive_sha256 = sha256_file(ARCHIVE_PATH)
        assert archive_sha256 == EXPECTED_ARCHIVE_SHA256, (
            'Unified v2 archive fingerprint mismatch',
            archive_sha256,
            EXPECTED_ARCHIVE_SHA256,
        )

        if not DATASET_YAML.is_file():
            print('Restoring verified v2 dataset to local Colab storage...')
            safe_extract_tar(ARCHIVE_PATH, ROOT / 'datasets' / 'processed')
        else:
            print('Using the existing local v2 dataset.')

        assert DATASET_YAML.is_file(), DATASET_YAML
        print('Dataset:', DATASET_ROOT)
        print(f'Free local disk: {shutil.disk_usage(ROOT).free / 2**30:.2f} GiB')
        """
    ),
    markdown(
        """
        ## 4. Select the server architecture and controlled training profile

        Start with `MODEL_SCALE = 's'`. For later experiments change this single
        value to `m`, `l` or `x` and restart the runtime. Explicit per-scale batch
        sizes keep resume behavior reproducible. `BATCH_OVERRIDE` may be used only
        if the selected Colab GPU cannot fit the default; doing so changes the
        protocol hash and therefore requires a distinct run name suffix.
        """
    ),
    code(
        """
        MODEL_SCALE = 's'                 # one of: s, m, l, x
        BATCH_OVERRIDE = None             # e.g. 8; keep None whenever possible
        RUN_VARIANT = 'v1_fastio'         # change if training protocol changes

        SUPPORTED_SCALES = {'s', 'm', 'l', 'x'}
        assert MODEL_SCALE in SUPPORTED_SCALES, MODEL_SCALE

        BATCH_BY_SCALE = {'s': 16, 'm': 8, 'l': 4, 'x': 2}
        EVAL_BATCH_BY_SCALE = {'s': 32, 'm': 16, 'l': 8, 'x': 4}
        EXPECTED_MIN_VRAM_GIB = {'s': 10, 'm': 12, 'l': 14, 'x': 15}

        TRAIN_BATCH = int(BATCH_OVERRIDE or BATCH_BY_SCALE[MODEL_SCALE])
        EVAL_BATCH_SIZE = EVAL_BATCH_BY_SCALE[MODEL_SCALE]
        MODEL_WEIGHTS = f'yolo26{MODEL_SCALE}.pt'

        EXPERIMENTS_ROOT = DRIVE_ROOT / 'experiments'
        RUN_NAME = f'sh17_pictor_construction_v2_yolo26{MODEL_SCALE}_{RUN_VARIANT}'
        if BATCH_OVERRIDE is not None:
            RUN_NAME += f'_batch{TRAIN_BATCH}'
        RUN_DIR = EXPERIMENTS_ROOT / RUN_NAME

        TRAIN_CONFIG = {
            'data': str(DATASET_YAML),
            'epochs': 100,
            'patience': 25,
            'imgsz': 640,
            'batch': TRAIN_BATCH,
            'nbs': 64,
            'device': 0,
            'workers': 2,
            'cache': 'disk',
            'amp': True,
            'seed': 42,
            'deterministic': True,
            'optimizer': 'auto',
            'close_mosaic': 10,
            'save': True,
            'save_period': 10,
            'val': True,
            'plots': True,
            'verbose': True,
            'project': str(EXPERIMENTS_ROOT),
            'name': RUN_NAME,
            'exist_ok': True,
        }
        YOLO26_END2END = False

        LAST_CHECKPOINT = RUN_DIR / 'weights' / 'last.pt'
        BEST_CHECKPOINT = RUN_DIR / 'weights' / 'best.pt'
        RESULTS_CSV = RUN_DIR / 'results.csv'
        TRAINING_COMPLETE = RUN_DIR / 'training_complete.json'
        EVALUATION_COMPLETE = RUN_DIR / 'evaluation_complete.json'
        METADATA_DIR = RUN_DIR / 'metadata'

        print('Run:', RUN_NAME)
        print('Initial weights:', MODEL_WEIGHTS)
        print('Persistent output:', RUN_DIR)
        display(pd.DataFrame([TRAIN_CONFIG]))
        """
    ),
    markdown("## 5. Dataset, source-aware evaluation and GPU preflight"),
    code(
        """
        assert ultralytics.__version__ == '8.4.112', ultralytics.__version__
        assert torch.cuda.is_available(), 'CUDA GPU unavailable. Select a GPU runtime.'

        gpu = torch.cuda.get_device_properties(0)
        free_cuda, total_cuda = torch.cuda.mem_get_info(0)
        total_vram_gib = total_cuda / 2**30
        print('GPU:', gpu.name)
        print(f'GPU memory: {free_cuda / 2**30:.2f} / {total_vram_gib:.2f} GiB free')
        if total_vram_gib < EXPECTED_MIN_VRAM_GIB[MODEL_SCALE]:
            print(
                f'WARNING: YOLO26{MODEL_SCALE} may not fit with batch={TRAIN_BATCH}. '
                'If CUDA OOM occurs, reduce BATCH_OVERRIDE, choose a larger GPU, '
                'and use a new RUN_VARIANT.'
            )

        model_probe = YOLO(MODEL_WEIGHTS)
        assert model_probe.task == 'detect'
        parameter_count = sum(parameter.numel() for parameter in model_probe.model.parameters())
        print(f'YOLO26{MODEL_SCALE} parameters: {parameter_count:,}')
        model_probe.info()
        del model_probe

        with DATASET_YAML.open('r', encoding='utf-8') as handle:
            dataset_config = yaml.safe_load(handle)

        dataset_names = {
            int(class_id): class_name
            for class_id, class_name in dataset_config['names'].items()
        }
        expected_names = {
            0: 'person',
            1: 'helmet',
            2: 'safety_vest',
            3: 'gloves',
            4: 'safety_boots',
        }
        assert dataset_names == expected_names, dataset_names

        split_counts = {}
        for split in ('train', 'val', 'test'):
            image_dir = DATASET_ROOT / dataset_config[split]
            label_dir = DATASET_ROOT / 'labels' / split
            image_stems = {path.stem for path in image_dir.iterdir() if path.is_file()}
            label_stems = {path.stem for path in label_dir.glob('*.txt')}
            assert image_stems == label_stems, split
            split_counts[split] = len(image_stems)
        assert split_counts == {'train': 7288, 'val': 1879, 'test': 1107}, split_counts

        manifest_path = DATASET_ROOT / 'source_manifest.csv'
        assert manifest_path.is_file(), manifest_path
        manifest = pd.read_csv(manifest_path)
        assert len(manifest) == 10274
        assert int(manifest.annotations.sum()) == 30776
        assert set(manifest.source_dataset) == {'sh17', 'pictor_ppe', 'construction_ppe'}

        class_counts = Counter()
        support_rows = []
        for row in manifest.itertuples(index=False):
            row_counts = Counter()
            label_path = DATASET_ROOT / 'labels' / row.split / row.label
            for line in label_path.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                tokens = line.split()
                assert len(tokens) == 5
                class_id = int(tokens[0])
                coordinates = [float(value) for value in tokens[1:]]
                assert class_id in dataset_names
                assert all(math.isfinite(value) and 0 <= value <= 1 for value in coordinates)
                class_counts[class_id] += 1
                row_counts[class_id] += 1
            assert sum(row_counts.values()) == int(row.annotations)
            support_rows.append({dataset_names[i]: row_counts[i] for i in dataset_names})

        support_df = pd.DataFrame(support_rows).fillna(0).astype(int)
        manifest = pd.concat([manifest.reset_index(drop=True), support_df], axis=1)
        assert [class_counts[index] for index in range(5)] == [18529, 4292, 2175, 4209, 1571]

        EVALUATION_CONTRACT_DIR = DATASET_ROOT / 'evaluation_contracts'
        EVALUATION_CONTRACT_DIR.mkdir(parents=True, exist_ok=True)
        evaluation_filters = {
            'legacy': {'sh17', 'pictor_ppe'},
            'construction_ppe': {'construction_ppe'},
        }
        evaluation_yamls = {'aggregate': DATASET_YAML}
        for evaluation_name, sources in evaluation_filters.items():
            subset = manifest[
                (manifest.split == 'test') & (manifest.source_dataset.isin(sources))
            ].copy()
            list_path = EVALUATION_CONTRACT_DIR / f'test_{evaluation_name}.txt'
            image_paths = [
                str(DATASET_ROOT / 'images' / 'test' / image_name)
                for image_name in subset.image
            ]
            list_path.write_text('\\n'.join(image_paths) + '\\n', encoding='utf-8')
            evaluation_yaml = EVALUATION_CONTRACT_DIR / f'dataset_eval_{evaluation_name}.yaml'
            definition = {
                'path': str(DATASET_ROOT),
                'train': 'images/train',
                'val': 'images/val',
                'test': str(list_path),
                'names': dataset_names,
            }
            with evaluation_yaml.open('w', encoding='utf-8') as handle:
                yaml.safe_dump(definition, handle, sort_keys=False)
            evaluation_yamls[evaluation_name] = evaluation_yaml

        evaluation_manifests = {
            'aggregate': manifest[manifest.split == 'test'].copy(),
            'legacy': manifest[
                (manifest.split == 'test')
                & (manifest.source_dataset.isin({'sh17', 'pictor_ppe'}))
            ].copy(),
            'construction_ppe': manifest[
                (manifest.split == 'test')
                & (manifest.source_dataset == 'construction_ppe')
            ].copy(),
        }
        assert {name: len(frame) for name, frame in evaluation_manifests.items()} == {
            'aggregate': 1107,
            'legacy': 966,
            'construction_ppe': 141,
        }
        expected_test_support = {
            'aggregate': [2011, 567, 230, 427, 211],
            'legacy': [1775, 375, 52, 264, 0],
            'construction_ppe': [236, 192, 178, 163, 211],
        }
        for evaluation_name, frame in evaluation_manifests.items():
            observed = [int(frame[class_name].sum()) for class_name in dataset_names.values()]
            assert observed == expected_test_support[evaluation_name], (evaluation_name, observed)

        source_summary = manifest.groupby(['split', 'source_dataset'], as_index=False).agg(
            images=('image', 'size'), annotations=('annotations', 'sum')
        )
        test_support_table = pd.DataFrame([
            {
                'evaluation': name,
                **{
                    class_name: int(frame[class_name].sum())
                    for class_name in dataset_names.values()
                },
            }
            for name, frame in evaluation_manifests.items()
        ])
        print('Dataset splits:', split_counts)
        display(source_summary)
        display(test_support_table)
        """
    ),
    markdown("## 6. Detect run state and freeze the experiment protocol"),
    code(
        """
        METADATA_DIR.mkdir(parents=True, exist_ok=True)

        protocol = {
            'architecture': f'yolo26{MODEL_SCALE}',
            'model_weights': MODEL_WEIGHTS,
            'ultralytics': ultralytics.__version__,
            'training': {
                key: value
                for key, value in TRAIN_CONFIG.items()
                if key not in {'project', 'name', 'exist_ok'}
            },
            'evaluation_batch_size': EVAL_BATCH_SIZE,
            'evaluation_end2end': YOLO26_END2END,
            'dataset_archive_sha256': EXPECTED_ARCHIVE_SHA256,
            'dataset_images': len(manifest),
            'dataset_annotations': int(manifest.annotations.sum()),
            'dataset_classes': dataset_names,
        }
        protocol_json = json.dumps(protocol, sort_keys=True, separators=(',', ':'))
        protocol_sha256 = hashlib.sha256(protocol_json.encode('utf-8')).hexdigest()
        protocol_path = METADATA_DIR / 'protocol.json'

        if protocol_path.is_file():
            stored_protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
            assert stored_protocol['sha256'] == protocol_sha256, (
                'Existing run uses a different protocol. Choose a new RUN_VARIANT.'
            )
        else:
            protocol_path.write_text(
                json.dumps({'sha256': protocol_sha256, 'protocol': protocol}, indent=2),
                encoding='utf-8',
            )

        completed_epochs = 0
        if RESULTS_CSV.is_file():
            prior_history = pd.read_csv(RESULTS_CSV)
            prior_history.columns = prior_history.columns.str.strip()
            if not prior_history.empty and 'epoch' in prior_history:
                completed_epochs = int(prior_history.epoch.max()) + 1

        if BEST_CHECKPOINT.is_file() and (
            TRAINING_COMPLETE.is_file() or completed_epochs >= TRAIN_CONFIG['epochs']
        ):
            run_state = 'trained'
        elif LAST_CHECKPOINT.is_file():
            run_state = 'resume'
        else:
            run_state = 'new'

        print('Protocol SHA-256:', protocol_sha256)
        print('Completed epochs found:', completed_epochs)
        print('Detected run state:', run_state)
        """
    ),
    markdown("## 7. Persist provenance and environment"),
    code(
        """
        source_artifacts = [
            DATASET_ROOT / 'dataset.yaml',
            DATASET_ROOT / 'source_manifest.csv',
            DATASET_ROOT / 'class_summary.csv',
            DATASET_ROOT / 'source_split_summary.csv',
            DATASET_ROOT / 'preparation_summary.json',
            DATASET_ROOT / 'excluded_cross_source_duplicates.csv',
            EVALUATION_CONTRACT_DIR / 'test_legacy.txt',
            EVALUATION_CONTRACT_DIR / 'test_construction_ppe.txt',
            EVALUATION_CONTRACT_DIR / 'dataset_eval_legacy.yaml',
            EVALUATION_CONTRACT_DIR / 'dataset_eval_construction_ppe.yaml',
        ]
        if ARCHIVE_METADATA_PATH.is_file():
            source_artifacts.append(ARCHIVE_METADATA_PATH)

        artifact_fingerprints = {}
        for source_path in source_artifacts:
            assert source_path.is_file(), f'Missing experiment artifact: {source_path}'
            destination_name = (
                'dataset_archive.json'
                if source_path == ARCHIVE_METADATA_PATH
                else source_path.name
            )
            shutil.copy2(source_path, METADATA_DIR / destination_name)
            artifact_fingerprints[destination_name] = sha256_file(source_path)

        manifest.to_csv(METADATA_DIR / 'source_manifest_with_class_support.csv', index=False)
        source_summary.to_csv(METADATA_DIR / 'source_split_summary_verified.csv', index=False)
        test_support_table.to_csv(METADATA_DIR / 'evaluation_test_support.csv', index=False)

        environment = {
            'captured_at_utc': datetime.now(timezone.utc).isoformat(),
            'python': platform.python_version(),
            'platform': platform.platform(),
            'ultralytics': ultralytics.__version__,
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'gpu': gpu.name,
            'gpu_total_memory_bytes': gpu.total_memory,
        }
        experiment_config = {
            'run_name': RUN_NAME,
            'model_scale': MODEL_SCALE,
            'model_weights': MODEL_WEIGHTS,
            'parameter_count_pretrained': parameter_count,
            'training': TRAIN_CONFIG,
            'dataset_splits': split_counts,
            'dataset_classes': dataset_names,
            'evaluation_batch_size': EVAL_BATCH_SIZE,
            'protocol_sha256': protocol_sha256,
            'artifact_sha256': artifact_fingerprints,
        }
        (METADATA_DIR / 'environment.json').write_text(
            json.dumps(environment, indent=2), encoding='utf-8'
        )
        with (METADATA_DIR / 'experiment_config.yaml').open('w', encoding='utf-8') as handle:
            yaml.safe_dump(experiment_config, handle, sort_keys=False, allow_unicode=True)

        nvidia_smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=False)
        (METADATA_DIR / 'nvidia-smi.txt').write_text(nvidia_smi.stdout, encoding='utf-8')
        print('Experiment metadata:', METADATA_DIR)
        """
    ),
    markdown("## 8. Train or resume"),
    code(
        """
        if run_state == 'trained':
            print('Skipping training: the requested experiment is already complete.')
            model = YOLO(str(BEST_CHECKPOINT))
        elif run_state == 'resume':
            print('Resuming interrupted training from:', LAST_CHECKPOINT)
            model = YOLO(str(LAST_CHECKPOINT))
            train_results = model.train(resume=True)
        else:
            print(f'Starting a new YOLO26{MODEL_SCALE} run from COCO-pretrained weights...')
            model = YOLO(MODEL_WEIGHTS)
            train_results = model.train(**TRAIN_CONFIG)

        assert BEST_CHECKPOINT.is_file(), f'Missing best checkpoint: {BEST_CHECKPOINT}'
        assert LAST_CHECKPOINT.is_file(), f'Missing last checkpoint: {LAST_CHECKPOINT}'

        final_history = pd.read_csv(RESULTS_CSV)
        final_history.columns = final_history.columns.str.strip()
        completed_epochs = int(final_history.epoch.max()) + 1
        if not TRAINING_COMPLETE.is_file():
            training_marker = {
                'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                'best_checkpoint': str(BEST_CHECKPOINT),
                'last_checkpoint': str(LAST_CHECKPOINT),
                'protocol_sha256': protocol_sha256,
                'requested_epochs': TRAIN_CONFIG['epochs'],
                'completed_epochs': completed_epochs,
                'early_stopping_allowed': True,
            }
            TRAINING_COMPLETE.write_text(
                json.dumps(training_marker, indent=2), encoding='utf-8'
            )
        print('Training completion marker:', TRAINING_COMPLETE)
        """
    ),
    markdown("## 9. Learning curves"),
    code(
        """
        assert RESULTS_CSV.is_file(), f'Training log not found: {RESULTS_CSV}'
        training_history = pd.read_csv(RESULTS_CSV)
        training_history.columns = training_history.columns.str.strip()
        display(training_history.tail())

        metric_groups = {
            'Losses': [
                'train/box_loss', 'train/cls_loss', 'train/l1_loss', 'train/dfl_loss',
                'val/box_loss', 'val/cls_loss', 'val/l1_loss', 'val/dfl_loss',
            ],
            'Detection metrics': [
                'metrics/precision(B)', 'metrics/recall(B)',
                'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
            ],
        }
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        for axis, (title, columns) in zip(axes, metric_groups.items()):
            for column in columns:
                if column in training_history:
                    axis.plot(training_history['epoch'], training_history[column], label=column)
            axis.set_title(title)
            axis.set_xlabel('Epoch')
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
        fig.tight_layout()
        learning_curves_path = RUN_DIR / 'learning_curves_comparison_ready.png'
        fig.savefig(learning_curves_path, dpi=160, bbox_inches='tight')
        plt.show()
        print('Saved:', learning_curves_path)
        """
    ),
    markdown("## 10. Held-out aggregate and source-aware evaluation"),
    code(
        """
        assert TRAINING_COMPLETE.is_file()
        assert BEST_CHECKPOINT.is_file()

        evaluation_specs = {
            evaluation_name: {
                'yaml': evaluation_yamls[evaluation_name],
                'manifest': evaluation_manifests[evaluation_name],
            }
            for evaluation_name in ('aggregate', 'legacy', 'construction_ppe')
        }

        best_model = YOLO(str(BEST_CHECKPOINT))
        evaluation_results = {}
        for evaluation_name, specification in evaluation_specs.items():
            evaluation_yaml = specification['yaml']
            evaluation_manifest = specification['manifest']
            assert evaluation_yaml.is_file()
            print('\\nEvaluating:', evaluation_name)
            metrics = best_model.val(
                data=str(evaluation_yaml),
                split='test',
                imgsz=TRAIN_CONFIG['imgsz'],
                batch=EVAL_BATCH_SIZE,
                device=TRAIN_CONFIG['device'],
                workers=TRAIN_CONFIG['workers'],
                end2end=YOLO26_END2END,
                plots=True,
                save_json=True,
                verbose=True,
                project=str(RUN_DIR / 'evaluations'),
                name=f'test_{evaluation_name}',
                exist_ok=True,
            )
            overall = {key: float(value) for key, value in metrics.results_dict.items()}
            per_class = {}
            for class_id, class_name in dataset_names.items():
                support = int(evaluation_manifest[class_name].sum())
                per_class[class_name] = {
                    'ground_truth_instances': support,
                    'mAP50_95': float(metrics.box.maps[class_id]) if support > 0 else None,
                    'evaluable': support > 0,
                }
            evaluation_results[evaluation_name] = {
                'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
                'checkpoint': str(BEST_CHECKPOINT),
                'dataset_yaml': str(evaluation_yaml),
                'images': len(evaluation_manifest),
                'annotations': int(evaluation_manifest.annotations.sum()),
                'overall_metrics': overall,
                'per_class': per_class,
            }

        EVALUATION_COMPLETE.write_text(
            json.dumps(evaluation_results, indent=2), encoding='utf-8'
        )
        overall_table = pd.DataFrame([
            {'evaluation': name, **result['overall_metrics']}
            for name, result in evaluation_results.items()
        ])
        per_class_table = pd.DataFrame([
            {'evaluation': evaluation_name, 'class_name': class_name, **class_result}
            for evaluation_name, evaluation_result in evaluation_results.items()
            for class_name, class_result in evaluation_result['per_class'].items()
        ])
        overall_table.to_csv(RUN_DIR / 'evaluation_overall.csv', index=False)
        per_class_table.to_csv(RUN_DIR / 'evaluation_per_class.csv', index=False)
        display(overall_table)
        display(per_class_table)
        print('Evaluation summary:', EVALUATION_COMPLETE)
        """
    ),
    markdown("## 11. Frozen YOLO26n comparison and preliminary accuracy screen"),
    code(
        """
        YOLO26N_V2_REFERENCE_OVERALL = {
            'metrics/precision(B)': 0.850233,
            'metrics/recall(B)': 0.697558,
            'metrics/mAP50(B)': 0.761983,
            'metrics/mAP50-95(B)': 0.465851,
        }
        YOLO26N_V2_REFERENCE_CLASSES = {
            'person': 0.654613,
            'helmet': 0.430808,
            'safety_vest': 0.525664,
            'gloves': 0.331322,
            'safety_boots': 0.386846,
        }

        aggregate_metrics = evaluation_results['aggregate']['overall_metrics']
        aggregate_classes = evaluation_results['aggregate']['per_class']

        overall_comparison = pd.DataFrame([
            {
                'metric': metric,
                'yolo26n_v2_reference': reference,
                f'yolo26{MODEL_SCALE}_v2_candidate': float(aggregate_metrics[metric]),
                'absolute_delta': float(aggregate_metrics[metric]) - reference,
            }
            for metric, reference in YOLO26N_V2_REFERENCE_OVERALL.items()
        ])
        class_comparison = pd.DataFrame([
            {
                'class_name': class_name,
                'yolo26n_v2_reference_mAP50_95': reference,
                f'yolo26{MODEL_SCALE}_v2_candidate_mAP50_95': aggregate_classes[class_name]['mAP50_95'],
                'absolute_delta': aggregate_classes[class_name]['mAP50_95'] - reference,
                'test_instances': aggregate_classes[class_name]['ground_truth_instances'],
            }
            for class_name, reference in YOLO26N_V2_REFERENCE_CLASSES.items()
        ])

        # A larger remote model should at least preserve aggregate mAP50-95. Allow a
        # small per-class tolerance because test support is limited for some PPEs.
        aggregate_noninferior = (
            float(aggregate_metrics['metrics/mAP50-95(B)'])
            >= YOLO26N_V2_REFERENCE_OVERALL['metrics/mAP50-95(B)']
        )
        class_floor_pass = bool((class_comparison.absolute_delta >= -0.015).all())
        accuracy_screen_pass = bool(aggregate_noninferior and class_floor_pass)

        comparison_report = {
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'candidate': RUN_NAME,
            'reference': 'sh17_pictor_construction_v2_yolo26n_v1_fastio',
            'dataset_contract': 'frozen sh17_pictor_construction_v2_640_v1',
            'architecture_only_comparison': True,
            'accuracy_screen_pass': accuracy_screen_pass,
            'screen_definition': {
                'aggregate_mAP50_95_must_not_drop': True,
                'maximum_per_class_mAP50_95_drop': 0.015,
                'deployment_latency_gate': 'PENDING_RTX_3050_END_TO_END_BENCHMARK',
            },
            'overall_comparison': overall_comparison.to_dict(orient='records'),
            'class_comparison': class_comparison.to_dict(orient='records'),
        }
        overall_comparison.to_csv(
            RUN_DIR / f'comparison_yolo26{MODEL_SCALE}_vs_yolo26n_v2_overall.csv', index=False
        )
        class_comparison.to_csv(
            RUN_DIR / f'comparison_yolo26{MODEL_SCALE}_vs_yolo26n_v2_per_class.csv', index=False
        )
        (RUN_DIR / 'server_candidate_report.json').write_text(
            json.dumps(comparison_report, indent=2), encoding='utf-8'
        )

        display(overall_comparison)
        display(class_comparison)
        print('PRELIMINARY ACCURACY SCREEN:', 'PASS' if accuracy_screen_pass else 'FAIL')
        print('SERVER PROMOTION: PENDING measured RTX 3050 end-to-end latency.')
        """
    ),
    markdown("## 12. Evaluation plots"),
    code(
        """
        from IPython.display import Image as NotebookImage
        from IPython.display import display as notebook_display

        plot_names = [
            'confusion_matrix_normalized.png',
            'confusion_matrix.png',
            'BoxPR_curve.png',
            'BoxF1_curve.png',
            'BoxP_curve.png',
            'BoxR_curve.png',
        ]
        for evaluation_name in evaluation_specs:
            evaluation_dir = RUN_DIR / 'evaluations' / f'test_{evaluation_name}'
            print('\\n', evaluation_name.upper())
            for plot_name in plot_names:
                plot_path = evaluation_dir / plot_name
                if plot_path.is_file():
                    print(plot_name)
                    notebook_display(NotebookImage(filename=str(plot_path), width=900))
        """
    ),
    markdown("## 13. Source-aware qualitative predictions"),
    code(
        """
        def source_aware_sample(source_dataset: str, total: int = 8) -> pd.DataFrame:
            candidates = manifest[
                (manifest.split == 'test')
                & (manifest.source_dataset == source_dataset)
                & (manifest.annotations > 0)
            ].copy()
            chosen_indices = []
            for offset, class_name in enumerate(('safety_boots', 'safety_vest', 'gloves')):
                available = candidates[
                    (candidates[class_name] > 0)
                    & (~candidates.index.isin(chosen_indices))
                ]
                if not available.empty:
                    sampled = available.sample(
                        n=min(2, len(available)),
                        random_state=TRAIN_CONFIG['seed'] + offset,
                    )
                    chosen_indices.extend(sampled.index.tolist())
            remaining = candidates[~candidates.index.isin(chosen_indices)]
            if len(chosen_indices) < total and not remaining.empty:
                fill = remaining.sample(
                    n=min(total - len(chosen_indices), len(remaining)),
                    random_state=TRAIN_CONFIG['seed'] + 10,
                )
                chosen_indices.extend(fill.index.tolist())
            return candidates.loc[chosen_indices]


        for source_dataset in ('sh17', 'pictor_ppe', 'construction_ppe'):
            sample = source_aware_sample(source_dataset)
            sample_paths = [
                str(DATASET_ROOT / 'images' / 'test' / image_name)
                for image_name in sample.image
            ]
            best_model.predict(
                source=sample_paths,
                imgsz=TRAIN_CONFIG['imgsz'],
                conf=0.25,
                iou=0.7,
                device=TRAIN_CONFIG['device'],
                end2end=YOLO26_END2END,
                save=True,
                project=str(RUN_DIR),
                name=f'qualitative_{source_dataset}',
                exist_ok=True,
            )
            prediction_dir = RUN_DIR / f'qualitative_{source_dataset}'
            print('\\n', source_dataset.upper())
            for prediction_path in sorted(prediction_dir.iterdir()):
                if prediction_path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                    notebook_display(NotebookImage(filename=str(prediction_path), width=700))
        """
    ),
    markdown(
        """
        ## 14. Colab GPU batch-1 smoke benchmark

        This benchmark checks that the checkpoint executes and records a comparable
        diagnostic. It is **not** the deployment KPI: Colab GPU, network stack,
        preprocessing and server load differ from the RTX 3050 environment.
        """
    ),
    code(
        """
        benchmark_manifest = evaluation_manifests['aggregate'].sample(
            n=40, random_state=TRAIN_CONFIG['seed'] + 100
        )
        benchmark_paths = [
            str(DATASET_ROOT / 'images' / 'test' / image_name)
            for image_name in benchmark_manifest.image
        ]

        for image_path in benchmark_paths[:5]:
            best_model.predict(
                source=image_path,
                imgsz=TRAIN_CONFIG['imgsz'],
                device=TRAIN_CONFIG['device'],
                conf=0.25,
                iou=0.7,
                end2end=YOLO26_END2END,
                verbose=False,
            )

        timing_rows = []
        for image_path in benchmark_paths[5:]:
            started = time.perf_counter()
            result = best_model.predict(
                source=image_path,
                imgsz=TRAIN_CONFIG['imgsz'],
                device=TRAIN_CONFIG['device'],
                conf=0.25,
                iou=0.7,
                end2end=YOLO26_END2END,
                verbose=False,
            )[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - started) * 1000
            timing_rows.append({
                'image': Path(image_path).name,
                'preprocess_ms': float(result.speed['preprocess']),
                'inference_ms': float(result.speed['inference']),
                'postprocess_ms': float(result.speed['postprocess']),
                'python_wall_ms': wall_ms,
                'detections': len(result.boxes),
            })

        benchmark_df = pd.DataFrame(timing_rows)
        benchmark_df.to_csv(RUN_DIR / 'colab_gpu_batch1_benchmark.csv', index=False)
        benchmark_summary = {
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'gpu': gpu.name,
            'model': f'yolo26{MODEL_SCALE}',
            'checkpoint': str(BEST_CHECKPOINT),
            'input_size': TRAIN_CONFIG['imgsz'],
            'warmup_runs': 5,
            'measured_runs': len(benchmark_df),
            'diagnostic_only_not_deployment_kpi': True,
            'statistics_ms': {
                column: {
                    'mean': float(benchmark_df[column].mean()),
                    'median': float(benchmark_df[column].median()),
                    'p95': float(benchmark_df[column].quantile(0.95)),
                    'max': float(benchmark_df[column].max()),
                }
                for column in ('preprocess_ms', 'inference_ms', 'postprocess_ms', 'python_wall_ms')
            },
        }
        (RUN_DIR / 'colab_gpu_batch1_benchmark.json').write_text(
            json.dumps(benchmark_summary, indent=2), encoding='utf-8'
        )
        display(pd.DataFrame(benchmark_summary['statistics_ms']).T)
        """
    ),
    markdown("## 15. Package the best PyTorch checkpoint for the remote server"),
    code(
        """
        SERVER_MODEL_DIR = DRIVE_ROOT / 'models' / 'server'
        SERVER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        artifact_stem = f'yolo26{MODEL_SCALE}_sh17_pictor_construction_v2_640_v1_best'
        persisted_checkpoint = SERVER_MODEL_DIR / f'{artifact_stem}.pt'
        persisted_manifest = SERVER_MODEL_DIR / f'{artifact_stem}.json'
        persisted_package = SERVER_MODEL_DIR / f'{artifact_stem}.zip'

        source_checkpoint_sha256 = sha256_file(BEST_CHECKPOINT)
        if persisted_checkpoint.exists():
            assert sha256_file(persisted_checkpoint) == source_checkpoint_sha256, (
                'A different server checkpoint already uses this filename. '
                'Increment RUN_VARIANT and artifact version instead of overwriting it.'
            )
        else:
            shutil.copy2(BEST_CHECKPOINT, persisted_checkpoint)

        deployed_model = YOLO(str(BEST_CHECKPOINT))
        trained_parameter_count = sum(
            parameter.numel() for parameter in deployed_model.model.parameters()
        )
        deployment_manifest = {
            'schema_version': 1,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'model_id': f'yolo26{MODEL_SCALE}-ppe-v2-640',
            'model_version': '1',
            'architecture': f'yolo26{MODEL_SCALE}',
            'task': 'detect',
            'runtime': 'ultralytics-pytorch',
            'precision': 'unquantized-pytorch-checkpoint',
            'training_amp': bool(TRAIN_CONFIG['amp']),
            'input_size': [640, 640],
            'classes': dataset_names,
            'class_count': len(dataset_names),
            'parameter_count': trained_parameter_count,
            'source_run': RUN_NAME,
            'source_checkpoint': str(BEST_CHECKPOINT),
            'dataset_contract': 'sh17_pictor_construction_v2_640_v1',
            'dataset_archive_sha256': EXPECTED_ARCHIVE_SHA256,
            'protocol_sha256': protocol_sha256,
            'checkpoint_filename': persisted_checkpoint.name,
            'checkpoint_sha256': source_checkpoint_sha256,
            'checkpoint_size_bytes': persisted_checkpoint.stat().st_size,
            'recommended_confidence': 0.25,
            'recommended_iou': 0.45,
            'aggregate_test_metrics': evaluation_results['aggregate']['overall_metrics'],
            'aggregate_per_class': evaluation_results['aggregate']['per_class'],
            'accuracy_screen_pass': accuracy_screen_pass,
            'server_latency_status': 'PENDING_RTX_3050_END_TO_END_BENCHMARK',
            'colab_smoke_benchmark': benchmark_summary,
        }
        manifest_text = json.dumps(deployment_manifest, indent=2)
        if persisted_manifest.exists():
            stored_manifest = json.loads(persisted_manifest.read_text(encoding='utf-8'))
            assert stored_manifest['checkpoint_sha256'] == source_checkpoint_sha256, (
                'Existing manifest belongs to a different checkpoint.'
            )
        else:
            persisted_manifest.write_text(manifest_text, encoding='utf-8')

        if not persisted_package.exists():
            with zipfile.ZipFile(persisted_package, mode='w', compression=zipfile.ZIP_DEFLATED) as archive:
                archive.write(persisted_checkpoint, arcname=persisted_checkpoint.name)
                archive.write(persisted_manifest, arcname=persisted_manifest.name)

        export_marker = RUN_DIR / 'server_export_complete.json'
        export_marker.write_text(
            json.dumps({
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'checkpoint': str(persisted_checkpoint),
                'manifest': str(persisted_manifest),
                'package': str(persisted_package),
                'checkpoint_sha256': source_checkpoint_sha256,
            }, indent=2),
            encoding='utf-8',
        )

        print('Server checkpoint:', persisted_checkpoint)
        print('SHA-256:', source_checkpoint_sha256)
        print('Manifest:', persisted_manifest)
        print('Package:', persisted_package)
        print('No existing server artifacts were overwritten.')
        """
    ),
    markdown("## 16. Final artifact inventory and handoff"),
    code(
        """
        artifacts = [
            {
                'path': str(path.relative_to(RUN_DIR)),
                'size_MiB': round(path.stat().st_size / 2**20, 3),
            }
            for path in sorted(RUN_DIR.rglob('*'))
            if path.is_file()
        ]
        artifact_df = pd.DataFrame(artifacts)
        display(artifact_df)
        print(f'Total experiment size: {artifact_df["size_MiB"].sum():.2f} MiB')
        print('Best checkpoint:', BEST_CHECKPOINT)
        print('Experiment directory:', RUN_DIR)
        print('Evaluation summary:', EVALUATION_COMPLETE)
        print('Server artifact:', persisted_checkpoint)
        print('\\nNext step: copy the .pt and JSON manifest to PPERemoteInference/models,')
        print('then benchmark the candidate on the RTX 3050 under identical load.')
        """
    ),
    markdown(
        """
        ## Running the remaining scales

        After YOLO26s completes, start a fresh Colab runtime and change only
        `MODEL_SCALE` to `m`, then `l`, then `x`. Do not reuse a partially completed
        run with a different batch size or protocol. Each architecture writes to a
        distinct Drive directory and produces a distinct server package.

        A larger architecture does not automatically require a larger dataset for a
        controlled comparison: keeping frozen v2 is essential to isolate model
        capacity. Watch the train/validation curves for overfitting. Dataset growth
        should be a later, separately versioned experiment if larger models saturate
        or overfit, rather than an uncontrolled change between candidates.
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


output = Path(__file__).with_name("colab_yolo26_server_v2.ipynb")
output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Generated {output} with {len(cells)} cells")
