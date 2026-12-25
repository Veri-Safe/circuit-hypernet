# Base-model feature localization

[Selectivity estimates (Table 9)](../../../../README.md#base-model-feature-groups) · [Counts and paired intervals (Table 12)](../../../../blog/localization_results_en.md) · [Final node groups (CSV)](selected_nodes.csv)

The [CSV](selected_nodes.csv) lists one node per row for each target and method. A node is identified by the pair `layer` and `feature_id` in the original base model and its transcoders. Retraining can change what those IDs represent.

The estimates compare the selected groups on the same test problems for each target. Direct and Joint used different development criteria, so the comparison cannot isolate the effect of the HyperNet readout alone.
