# Final test: claims fixed before looking

Draft of Dec 31, 2026. This replaces the Dec 30 version: the simulator search is now the tougher one
tuned in run 4. NOT FINAL until the practice run on real landscapes is in, because we may retrain.

Test set: 200 landscapes, numbers 2,000,000 to 2,000,199. Never planned on, trained on or looked at.
Models: the `r2` versions (trained on the original and the planner-chosen layouts), 3 seeds each,
averaged per landscape. Score: burned area prevented over 256 new fires per landscape.
"JEPA" below means the JEPA whose latents are also trained by the burned-area error.
"Simulator search" means `race` with the settings in `race_settings.txt`.

1. **Better than simple rules.** JEPA with 1 second beats the cross and the two lines.
2. **Better than the simulator in the same time.** JEPA with 1 second beats simulator search with 1 second.
3. **As good as a much longer search.** JEPA with 1 second is at most 1 point worse than simulator search
   with 120 seconds (the lower end of the 95% interval of the difference is above -1).
4. **Pure JEPA is not enough.** The JEPA trained only on latents scores lower than the JEPA above.
5. **No claim that the JEPA beats the pixel or direct model, or the 5-second simulator search.**
   We report those comparisons as they come out. In practice the 5-second search was only 0.6 points behind,
   so claim 3 must always be reported together with the 5-second result.

Tests: paired Wilcoxon with Holm correction, plus 95% bootstrap intervals. All results get reported,
including claims that fail. Planning time includes making the planning fires. The models use the GPU and
the simulator uses every CPU core of the same PC. Training time is reported next to planning time.
