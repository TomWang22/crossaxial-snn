# MHEALTH progress update · November 16, 2026

The MHEALTH pipeline converts 10-second windows of right-forearm acceleration into XY, YZ and XZ trajectories. A three-branch spiking neural network classifies each window into one of 11 activities.

- **Initial 50 Hz result.** The model reached **0.7753 macro-F1** and **79.5% accuracy** on one held-out participant (subject 10).
- **Cycling vs. crouching.** On subject 10, the model classified 10 of 11 cycling windows as crouching. In the GIFs played at the same speed, the misclassified cycling example showed visibly faster movements than the correctly classified crouching example. The cause of the confusion is still open.
- **30 Hz and marker size.** Resampling now runs before the activity filters. On subject 7, it preserved all 119 accepted windows and their labels. On one walking window, the 3×3 marker increased the number of active input pixels from 3,467 to 17,259. Its effect on recognition quality remains to be measured.
- **Five-fold LOSOCV is underway.** Each run uses eight participants for training, one for validation and one for testing. The baseline uses 30 Hz and a 1×1 marker. Fold 1 finished training and validation, with macro-F1 of **0.6372** after epoch 1 and **0.4983** after epoch 2 on subject 6. Epoch 1 was selected. Fold 2 has started. Held-out testing is pending.

**Next step.** Finish the remaining folds and report test macro-F1 for each held-out participant, along with the mean and spread. Then compare the larger marker and one architecture change against the baseline on validation data.
