# UAV network intrusion detection

How much accuracy does a network traffic classifier lose when its inputs are perturbed? How much of that loss does adversarial training recover? This study compares five neural architectures on the **ISOT drone traffic dataset**, using both pooled and federated training.

[View the results notebook](notebooks/04_results.ipynb) · [Inspect the data split](notebooks/01_data.ipynb) · [Binary experiment](notebooks/02_binary.ipynb) · [Multiclass experiment](notebooks/03_multiclass.ipynb)

## Results at a glance

The binary task distinguishes regular traffic from attack captures. The multiclass task identifies regular traffic or one of ten attack families. Both use the same 25,000 test records.

| Task | Training seeds | Test accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Binary | 42, 43, 44 | [PNG](figures/binary_accuracy.png) · [PDF](figures/binary_accuracy.pdf) | [PNG](figures/binary_macro_f1.png) · [PDF](figures/binary_macro_f1.pdf) |
| Multiclass | 42 | [PNG](figures/multiclass_accuracy.png) · [PDF](figures/multiclass_accuracy.pdf) | [PNG](figures/multiclass_macro_f1.png) · [PDF](figures/multiclass_macro_f1.pdf) |

![Binary accuracy by model, evaluation condition and training regime](figures/binary_accuracy.png)

**How to read the panels.** Each column is an architecture. Each row uses a different test input. Within a row, the shaded groups show how the models were trained. The dashed line marks the undefended central model on that test. Binary accuracy starts at 0.50 to show small differences. The [detailed plots](figures/details) start at zero and include central training with each defense.

For example, under FGSM, the binary MLP averaged **82.41%** accuracy without defense and **96.38%** with AT-FGSM across the three federated methods and three seeds. The binary LSTM moved in the opposite direction, from **83.01% to 77.50%**. In one FedAvg run with AT-PGD (seed 43), it predicted regular traffic for every test record. The [validation history](results/binary/validation.csv) shows a sharp drop in the last round. These observations motivate studying convergence across seeds.

Multiclass accuracy gives more weight to common families. Macro-F1 averages each class's F1 equally. For example, the undefended central MLP achieved 92.98% accuracy and 0.691 macro-F1 on clean inputs. Use the [per-class scores](results/multiclass/classes.csv) to see where errors concentrate. A single multiclass seed gives no estimate of training variability.

## Start here

The saved notebooks display their outputs directly on GitHub. To explore the tables locally, select an existing Python environment in VS Code or install the dependencies in a new one. A CPU is sufficient for the saved reports.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/check.py
```

Select that Python interpreter as the notebook kernel. The original environment is recorded in [original-freeze.txt](results/environment/original-freeze.txt). It includes machine-specific packages. For GPU training, use a PyTorch build compatible with your device.

| Notebook | What to do |
| --- | --- |
| [01 · Data](notebooks/01_data.ipynb) | Check family counts, capture separation, duplicates and feature order. The row-level audit requires the prepared sample. |
| [02 · Binary](notebooks/02_binary.ipynb) | Inspect the three seeds, validation curves and binary test results. |
| [03 · Multiclass](notebooks/03_multiclass.ipynb) | Examine the 11 classes, calibration scores and per-class errors. |
| [04 · Results](notebooks/04_results.ipynb) | Check the score tables, compare paired outcomes and export figures. |

**Run All is read-only by default.** The last three notebooks work from the checked-in tables without weights or traffic records. To regenerate all panels and summaries from those tables, run `python src/figures.py`. The main figures are in [figures](figures), with [binary](figures/details/binary) and [multiclass](figures/details/multiclass) breakdowns below it.

## Run or resume an experiment

Change the configuration cell in notebook 02 or 03. Use one kernel per task. The original study tables remain in `results/`. New runs write to `runs/<task>/<mode>/<fingerprint>/`.

| MODE | Behavior |
| --- | --- |
| `saved` | Read archived scores. Missing combinations trigger an error. |
| `smoke` | Check the training and evaluation pipeline with five rows per family per split and one round. Discard these metrics. |
| `extend` | Reuse archived scores and train missing combinations with the study learning rates. |
| `evaluate` | Restore selected archived weights and recompute all three test conditions. |
| `train` | Train independently with the archived rates or a dictionary such as `RATES = {'MLP': 0.05}`. |
| `tune` | Repeat the clean validation search and train using the selected rates. |

To add two multiclass seeds, use the following in notebook 03 with the complete model list.

```python
MODE = "extend"
SEEDS = (42, 43, 44)
```

This reuses the 60 archived seed-42 configurations and schedules 120 new fits. Newly evaluated combinations have individual score tables, confusion matrices and capture or class details. Each run also writes a `latest.csv` for the latest completed selection. To plot that selection, use the panels in the experiment notebook. Notebook 04 always reads the archived study.

After an interruption, restart the kernel and run the same selection again. Each new fit atomically replaces its checkpoint after a complete round, including SCAFFOLD controls. An unfinished round runs again. Only one process should write to a given run directory. Source or data changes create a new cache. Restart the kernel after edits. The archive checks in `extend` and `evaluate` require the original source and prepared file bytes. Use `train` for modified experiments. Numerical failures stop the run for inspection.

### Local files

- Training and rescoring need `data/data.csv.gz`. The local study package includes this sample. It is excluded from Git pending redistribution review.
- Rescoring requires the optional checkpoint archive extracted at the repository root. Expect `checkpoints/binary/` and `checkpoints/multiclass/`. The archive holds 180 binary and 60 multiclass final PyTorch files. Verify with `sha256sum -c results/checkpoints.sha256` and `python src/check.py --weights`.
- [models.py](src/models.py) defines the networks, local SGD and training perturbations. [engine.py](src/engine.py) prepares inputs, aggregates clients and evaluates models. [workflow.py](src/workflow.py) manages modes and recovery. [figures.py](src/figures.py) controls plots independently of training.

## Data and labels

The [ISOT dataset description](https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2024/12/Drone-Dataset-Description_l.pdf) describes the traffic collection. Each label comes from the capture context, using the directory and filename. Legitimate records can appear during an attack capture. A positive prediction therefore describes the recording context and cannot establish that an individual packet is malicious.

| Split | Records | Use |
| --- | ---: | --- |
| Training | 67,500 | Fit the scaler and model |
| Validation | 7,500 | Select the learning rate |
| Test | 25,000 | Compare models on separate captures |
| External reserve | 6,000 | Binary recall only for three held-out attack families |

The [manifest](data/manifest.csv) assigns whole capture files to splits. The pipeline removes 12 columns, including identifiers, timing fields and constants, then excludes repeated float32 feature vectors as groups. Sampling uses fixed family quotas without replacement or SMOTE. Half of each main split is regular traffic. Individual attack families have unequal [counts](data/counts.csv). The external reserve contains Password Cracking, hulk and slowhttptest. It has no negative examples. See [binary recall by family](results/binary/families.csv) and filter by Split before aggregating.

The first five CSV columns are metadata. The 50 inputs follow in the order listed in [scale.csv](results/binary/scale.csv). Standardization uses training statistics only. Binary labels are 0 for regular and 1 for attack. Multiclass index 0 is Regular, followed by the ten other families in sorted order as shown in the [confusion matrix columns](results/multiclass/confusion.csv).

### Rebuild the sample from the original feature ZIP

Obtain the ISOT feature CSV archive from the dataset provider. Preserve the original directory structure. From the repository root, run these commands in a fresh working directory. Only use the intermediate pickle that you created locally.

```bash
mkdir -p runs/preparation
cd runs/preparation
python ../../src/preprocessing/prepare.py /path/to/new_feature_csv.zip
python ../../src/preprocessing/partition.py
python ../../src/preprocessing/select_rows.py
cd ../..
```

Compare the generated manifest, row IDs, feature order and counts with the archived study before placing the generated sample at `data/data.csv.gz`. Compression metadata can change the file fingerprint even when the rows agree. Keep the original sample for checkpoint evaluation.

## Models and assumptions

| Model | What it learns here | Main caveat |
| --- | --- | --- |
| MLP | Dense layers combine all features in each row. | A natural tabular baseline that may rely on capture-specific shortcuts. |
| CNN | One-dimensional filters scan adjacent feature columns. | Neighbouring columns need not represent related quantities. |
| RNN | A recurrent state summarizes the ordered columns. | Results may depend on the arbitrary column order. |
| GRU | Gates control which information persists across columns. | The sequence has no guaranteed temporal interpretation. |
| LSTM | A separate memory cell carries information across columns. | More parameters and marked variability in the binary runs warrant caution. |

All networks use widths 96, 192 and 96 with dropout 0.4 after the first layer. Each example is a single row. The recurrent models do not observe a time series of packets. No architecture comparison here isolates the effect of temporal memory.

## Experimental protocol

- **Central** pools all training rows. **FedAvg** averages local weights by client size. **FedProx** adds a proximal term with coefficient 0.01. **SCAFFOLD** uses control variates to correct local updates. Five simulated clients each receive 13,500 records stratified by family, with full participation. Clients do not correspond to individual drones.
- **Optimization** uses SGD, batch size 256, ten rounds and five local epochs per round. Central training uses 50 epochs. The number of sequential updates differs. The reported checkpoint is the final round. Binary classification uses one logit and a strict probability threshold above 0.5. Multiclass classification uses cross-entropy and argmax.
- **Calibration** ranks 0.01, 0.05, 0.1 and 0.2 by clean validation macro-F1 at round ten for undefended FedAvg, seed 42. Ties favor the smaller rate. All methods and defenses share the selected rate within each task and architecture. Binary RNN tuning preceded a numerical failure. The final binary RNN grid used gradient norm clipping at 1.0 with the selected rate 0.1. Multiclass RNN included clipping during tuning.
- **Adversarial training** averages clean and perturbed losses equally. FGSM takes one signed gradient step. PGD starts randomly and uses five projected steps. The standardized feature-space limit is 0.05 in the infinity norm. PGD uses step size 0.025 during training and 0.005 during testing, with one start. This setup can produce smaller drops under PGD than FGSM. Feature perturbations may have no physically valid packet equivalent. Random starts can differ across devices even with the same seed. The archived scores remain the reference for the reported experiments.
- **Interpretation** compares defenses within the same architecture, method, seed and test. To isolate federation, hold the defense fixed and compare with its matching central control. Binary means and sample standard deviations describe three initializations on one fixed split. Multiclass standard deviations are blank. Prior exploration used this dataset, and capture dates may remain correlated with labels. These results do not establish performance on new flights or real-world prevalence.

Full scores, calibration tables and round histories are under [binary results](results/binary) and [multiclass results](results/multiclass). The network definitions and local training procedure were adapted from the collaboration’s original federated training notebook. The software uses the [MIT license](LICENSE). Dataset terms remain with the provider.
