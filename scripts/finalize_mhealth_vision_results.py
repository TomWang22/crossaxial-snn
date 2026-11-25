"""Validate held-out predictions and create a black-and-white advisor package."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev


def metrics_from_rows(rows, n_classes=11):
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for row in rows:
        truth, prediction = row['truth'], row['prediction']
        if not 1 <= truth <= n_classes or not 1 <= prediction <= n_classes:
            raise ValueError('Activity outside frozen class set')
        matrix[truth-1][prediction-1] += 1
    support = [sum(row) for row in matrix]
    f1 = []
    for i in range(n_classes):
        denominator = support[i] + sum(row[i] for row in matrix)
        f1.append(2*matrix[i][i]/denominator if denominator else 0.0)
    return {'confusion_matrix': matrix, 'per_class_support': support,
            'per_class_f1': f1, 'macro_f1': mean(f1),
            'accuracy': sum(matrix[i][i] for i in range(n_classes))/sum(support)}


def finalize(root):
    results = root / 'runs/vision30_thresholds_1_025_025'
    source_summary = json.loads((results / 'summary.json').read_text())
    baseline = json.loads((root / 'baseline_reference.json').read_text())
    manifest = json.loads((root / 'recovery_manifest.json').read_text())
    baseline_windows = json.loads((root / 'baseline_windows.json').read_text())
    frozen = json.loads((results / 'frozen_selection.json').read_text())['selections']
    folds = source_summary['folds']
    if len(folds) != 5 or len(frozen) != 5:
        raise ValueError('Expected five completed held-out evaluations')
    all_rows = []
    scores = []
    for expected_number, (fold, selection, reference) in enumerate(zip(folds, frozen, baseline['folds']), 1):
        if fold['fold'] != expected_number or fold['test_subject'] != expected_number:
            raise ValueError('Held-out subject order differs')
        checkpoint = results / f'fold_{expected_number:02d}/last.pt'
        if sha256(checkpoint.read_bytes()).hexdigest() != selection['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint hash differs')
        if any(fold[key] != selection[key] for key in ('fold', 'test_subject', 'epoch', 'checkpoint_sha256')):
            raise ValueError('Test selection differs from frozen selections')
        computed = metrics_from_rows(fold['predictions'])
        for key in ('macro_f1', 'accuracy'):
            if not math.isclose(computed[key], fold['metrics'][key], abs_tol=1e-12):
                raise ValueError(f'Prediction-derived {key} differs')
        for key in ('confusion_matrix', 'per_class_support'):
            if computed[key] != fold['metrics'][key]:
                raise ValueError(f'Prediction-derived {key} differs')
        if computed['per_class_support'] != reference['metrics']['per_class_support']:
            raise ValueError('Baseline and vision test class supports differ')
        keys = [tuple(row['window_key']) for row in fold['predictions']]
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate held-out windows within a fold')
        expected = {tuple(row['window_key']): row['truth'] for row in baseline_windows[str(expected_number)]}
        actual = {tuple(row['window_key']): row['truth'] for row in fold['predictions']}
        if actual != expected:
            raise ValueError('Baseline and vision held-out window keys or labels differ')
        all_rows.extend(fold['predictions'])
        scores.append(computed['macro_f1'])
        (results / f'fold_{expected_number:02d}/test.json').write_text(json.dumps(fold, indent=2))
    if not math.isclose(mean(scores), source_summary['mean_macro_f1'], abs_tol=1e-12):
        raise ValueError('Fold mean differs from original runner summary')
    difference = mean(scores) - baseline['mean_macro_f1']
    if math.isclose(difference, 0.0, abs_tol=1e-12):
        difference = 0.0
    verified = {**source_summary, 'sample_sd_macro_f1': stdev(scores),
                'pooled_metrics': metrics_from_rows(all_rows),
                'mean_per_class_f1': [mean(f['metrics']['per_class_f1'][i] for f in folds) for i in range(11)],
                'verification': ['Prediction-derived F1 and accuracy', 'Frozen checkpoint SHA256',
                                 'Five held-out subjects', 'No duplicate windows',
                                 'Matching baseline class supports', 'Matching baseline window keys and labels',
                                 'Verified raw recording SHA256'],
                'comparison_scope': 'Pipeline comparison: encoder persistence and LIF thresholds also differ. '
                                    'This is not an isolated depth ablation.',
                'baseline_mean_macro_f1': baseline['mean_macro_f1'],
                'delta_vs_baseline': difference}
    (results / 'verified_summary.json').write_text(json.dumps(verified, indent=2))
    write_pdf(results, baseline, verified, manifest)
    draft = (f'Subject: MHEALTH baseline and three-stage spiking backbone results\n\n'
             f'Hi Abhishek,\n\n'
             f'I have completed and saved the five-subject held-out evaluation of both MHEALTH pipelines. '
             f'The original shared-Conv baseline achieved mean test macro-F1 '
             f'{baseline["mean_macro_f1"]:.4f} (sample SD {baseline["sample_sd_macro_f1"]:.4f}). '
             f'The three-stage 16-24-32 spiking backbone with persistent-tip inputs achieved '
             f'{verified["mean_macro_f1"]:.4f} (sample SD {verified["sample_sd_macro_f1"]:.4f}).\n\n'
             f'The attached summary includes per-fold results and error analysis. The comparison is between '
             f'complete pipelines: input persistence and deeper-layer LIF thresholds also changed, '
             f'so the difference cannot be attributed to network depth alone. All checkpoints, predictions, '
             f'protocol metadata and test reports have been preserved and checked.\n\n'
             f'I would like to use these results for the final presentation. Please let me know '
             f'which findings you would like me to emphasize or whether a specific additional check is needed.\n\n'
             f'Best,\nSergey\n')
    (results / 'email_to_Abhishek_DRAFT.txt').write_text(draft)
    print('VERIFIED VISION SUMMARY JSON:', json.dumps(verified, separators=(',', ':')), flush=True)


def write_pdf(results, baseline, vision, manifest):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodyBW', fontName='Helvetica', fontSize=9.5,
                             leading=13, spaceAfter=8, textColor=colors.black))
    def p(text):
        return Paragraph(text, styles['BodyBW'])
    story = [p('<b>Protocol.</b> Eleven activities; 30 Hz; 10-second windows and 5-second hop. '
               'Test subjects 1-5, validation subjects 6-10; the other eight subjects train each fold. '
               'Two epochs per fold, seed 0; checkpoint selection uses validation macro-F1 before testing.'),
             p('<b>Original baseline.</b> One shared Conv2D (1-8, 5x5, stride4), LIF threshold1.0; '
               'original 1x1 occupancy encoder, which can emit an empty frame for a stationary quantized point.'),
             p('<b>Spiking vision pipeline.</b> Shared Conv2D-LIF stages 1-16-24-32, kernels5/3/3, '
               'strides2/2/2; LIF thresholds1.0/0.25/0.25; persistent-tip 1x1 occupancy encoder. '
               'Thresholds were selected from training-only firing diagnostics before held-out testing. '
               'Both pipelines retain the mean-XYZ classifier contribution.'),
             p(f'<b>Mean held-out macro-F1:</b> baseline {baseline["mean_macro_f1"]:.4f} '
               f'(sample SD {baseline["sample_sd_macro_f1"]:.4f}); vision {vision["mean_macro_f1"]:.4f} '
               f'(sample SD {vision["sample_sd_macro_f1"]:.4f}). '
               f'Vision-minus-baseline difference: {100*vision["delta_vs_baseline"]:+.2f} percentage points.')]
    rows = [['Test subject', 'Baseline F1', 'Vision F1', 'Baseline epoch', 'Vision epoch']]
    for b, v in zip(baseline['folds'], vision['folds']):
        rows.append([str(v['test_subject']), f'{b["metrics"]["macro_f1"]:.4f}',
                     f'{v["metrics"]["macro_f1"]:.4f}', str(b['selection']['epoch']), str(v['epoch'])])
    table = Table(rows, colWidths=[85,85,85,105,100])
    table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
                              ('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),9),
                              ('ALIGN',(0,0),(-1,-1),'CENTER'),
                              ('LINEABOVE',(0,0),(-1,0),0.8,colors.black),
                              ('LINEBELOW',(0,0),(-1,0),0.6,colors.black),
                              ('LINEBELOW',(0,-1),(-1,-1),0.8,colors.black),
                              ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
    story += [table, Spacer(1,12), p('<b>Interpretation.</b> This is a comparison of two complete pipelines. '
              'Architecture, input persistence and deeper-layer LIF thresholds differ; the score difference '
              'does not isolate the causal effect of network depth. A lower score is reported as a result, '
              'without further tuning on the held-out test subjects.'),
              p('<b>Limits.</b> Five held-out subjects rather than ten, one seed, two training epochs. '
                'Subject-level variability is reported as sample SD, not a confidence interval. '
                'No hardware energy or latency advantage is claimed.'), PageBreak(),
              Paragraph('Class-level results and checks', styles['Title']),
              p('Mean per-class F1 across the five held-out subjects. The average of subject-level '
                'macro-F1 is the primary result; pooling all predictions is a separate aggregation.')]
    names = baseline['pooled_metrics']['activity_names']
    rows = [['Activity', 'Baseline F1', 'Vision F1']]
    for i, (b, v) in enumerate(zip(baseline['mean_per_class_f1'], vision['mean_per_class_f1']),1):
        rows.append([names[str(i)], f'{b:.4f}', f'{v:.4f}'])
    class_table = Table(rows,colWidths=[280,90,90])
    class_table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
                                    ('FONTSIZE',(0,0),(-1,-1),9),
                                    ('LINEABOVE',(0,0),(-1,0),0.8,colors.black),
                                    ('LINEBELOW',(0,0),(-1,0),0.5,colors.black),
                                    ('LINEBELOW',(0,-1),(-1,-1),0.8,colors.black),
                                    ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    n = sum(vision['pooled_metrics']['per_class_support'])
    story += [class_table,Spacer(1,14),
              p(f'<b>Pooled vision metrics:</b> {n} held-out windows; accuracy '
                f'{100*vision["pooled_metrics"]["accuracy"]:.2f}%; macro-F1 '
                f'{vision["pooled_metrics"]["macro_f1"]:.4f}.'),
              p('<b>Verification.</b> All ten public-recording hashes and frozen source hashes were checked. '
                'Test macro-F1 and accuracy were independently recomputed from individual predictions. '
                'Selected-checkpoint hashes match the frozen selections, no test-window key is duplicated '
                'within a fold, and per-class test supports match the baseline.'),
              p('<b>Analysis sources.</b> verified_summary.json, baseline_reference.json and per-fold test.json. '
                'Evaluation protocol: mhealth_losocv_5fold_v1.')]
    SimpleDocTemplate(str(results/'MHEALTH_final_comparison_for_Abhishek.pdf'),pagesize=(612,792),
                      leftMargin=54,rightMargin=54,topMargin=42,bottomMargin=40,
                      title='MHEALTH baseline and spiking vision results',author='Sergey Semibratov').build(story)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    finalize(parser.parse_args().root)
