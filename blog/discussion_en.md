## 7. Discussion and Limitations

C-HyperNet can learn to improve the base model’s answers without being told what went wrong. Using reference answers as supervision, it learns to generate a temporary weight update from the query and the circuit of the first attempt. Swapping circuits within a task family had little effect on overall accuracy, suggesting that C-HyperNet may rely on computational patterns shared across related problems.

Our probe found clues about familiar operations in the circuit encoding. We hypothesize that C-HyperNet uses these clues to generate updates that help the base model combine skills it already has. On And-Or problems where both models correctly performed AND and OR-L separately, C-HyperNet combined them successfully more often than Query-only. Feature ablations further suggest that some features in C-HyperNet contribute specifically to composition, as removing them can disrupt the combined proof while preserving both atomic skills.

Learning to modify a model may also help us understand it. C-HyperNet learned to generate weight updates without labels identifying which base-model features support each task. Yet its response to circuit edits helped us select features whose ablation had more task-specific effects. A comparison using the same selection rule for both methods would clarify how much the readout contributes.

#### Limitations and next steps

It remains unclear how C-HyperNet translates individual circuit features into weight updates that support skill composition. Our Lean evaluation covers only the first tactic, so we still need to test whether these gains extend to complete proofs and more complex reasoning tasks. Extracting a circuit for each problem also adds to inference cost.

#### Use of AI assistants

We used AI coding and writing assistants to help write scripts for experiments and data analysis, prepare figures, and draft and edit the manuscript. The authors directed the research design and take full responsibility for the content.

#### Impact statement

This work investigates how a model’s internal computation can inform temporary weight updates and help researchers identify features that affect its behavior. The reported evaluations concern first tactics and puzzle grids. An incorrect proof step can still follow a correct opening, and a candidate feature that matters on one set of tasks can also affect others. These limitations matter if generated updates or feature rankings are used to make decisions about the reliability of a model.

[Code](https://github.com/Veri-Safe/circuit-hypernet) · [Download PDF](https://hitzjq.github.io/Circuit-HyperNet-Blog/Circuit-HyperNet.pdf) · [DOI 10.5281/zenodo.25627093](https://doi.org/10.5281/zenodo.25627093)
