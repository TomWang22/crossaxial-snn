"""Classify MHEALTH windows by the nearest class center in mean raw XYZ."""

import argparse

import numpy as np

from crossaxial_snn.datasets.mhealth import ACTIVITY_NAMES, load_mhealth
from crossaxial_snn.mhealth_training import fixed_class_metrics


def mean_xyz(windows, activity_id):
    means = [window.acceleration_g.mean(axis=0) for window in windows
             if window.activity_id == activity_id]
    if not means:
        raise ValueError(f"No eligible windows for {ACTIVITY_NAMES[activity_id]}")
    return np.stack(means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-activities", action="store_true", help="Classify all 11 activities")
    args = parser.parse_args()
    activity_ids = tuple(ACTIVITY_NAMES) if args.all_activities else (1, 2)
    fit = load_mhealth(subject_ids=tuple(range(1, 9)))
    development = load_mhealth(subject_ids=(9,))
    fit_means = [mean_xyz(fit.windows, activity_id) for activity_id in activity_ids]
    centers = np.stack([means.mean(axis=0) for means in fit_means])

    print("Fit: participants 1–8. Each window contributes one mean XYZ vector.")
    for activity_id, means, center in zip(activity_ids, fit_means, centers):
        print(f"  {ACTIVITY_NAMES[activity_id]}: {len(means)} windows, XYZ center {center.round(3)} g")

    print(f"Development: participant 9. Predictions use {len(activity_ids)} activities.")
    truths = []
    predicted_ids = []
    for index, activity_id in enumerate(activity_ids):
        means = mean_xyz(development.windows, activity_id)
        distances = np.linalg.norm(means[:, None, :] - centers[None, :, :], axis=2)
        predictions = distances.argmin(axis=1)
        correct = int(np.count_nonzero(predictions == index))
        counts = np.bincount(predictions, minlength=len(activity_ids))
        distribution = ", ".join(
            f"{count} predicted {ACTIVITY_NAMES[predicted_id]}"
            for predicted_id, count in zip(activity_ids, counts) if count or not args.all_activities
        )
        print(f"  {ACTIVITY_NAMES[activity_id]}: {correct}/{len(means)} correct ({distribution})")
        truths.extend([activity_id] * len(means))
        predicted_ids.extend(activity_ids[prediction] for prediction in predictions)

    correct_total = sum(truth == prediction for truth, prediction in zip(truths, predicted_ids))
    window_total = len(truths)
    task = "11-class" if args.all_activities else "Two-class"
    print(f"{task} accuracy: {correct_total}/{window_total} ({correct_total / window_total:.1%})")
    if args.all_activities:
        metrics = fixed_class_metrics(truths, predicted_ids)
        print(f"11-class macro-F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
