# TimeFIRST

**Fix the Timeline First: A Plug-and-Play Retrofit for Sequential Tabular Generators**

TimeFIRST fixes an entity's event count and timestamps before generating its
attributes. This release contains the expanded four-dataset pipeline, seven
adapters, and the four downstream prediction tasks used in the paper.

![TimeFIRST overview](figures/fig_main.png)

## From source data to results

Use a fresh Linux checkout, Python 3.12, Git and an NVIDIA GPU. See
[environment setup](SETUP.md) for the exact upstream revisions, CUDA
requirements and local changes to the upstream implementations. Run from the
repository root. Obtain the source files below before starting the experiment.

```bash
git clone https://github.com/minkang1015/TimeFIRST.git
cd TimeFIRST
python3.12 setup/install.py
source .venv/kaggle/bin/activate
python -m unittest discover -s tests
CUDA_VISIBLE_DEVICES=0 python reproduce.py all --workers 4 --check
```

The default run trains the generators, produces both Base and +TimeFIRST
samples, runs the privacy and temporal comparisons, and evaluates the saved
samples. It writes new results to `results/` and compares the six empirical
tables with the [reference values](benchmarks/) at manuscript precision.
The reference CSVs are used only for the final comparison. Differences produce
a nonzero exit status and a report of the largest absolute difference per table.

### Required inputs

Obtain these datasets under their respective terms. Extract the listed files
without re-saving them. The repository does not distribute records or weights.

| Dataset | Directory and files under `poc/data/` | Entities | Events |
| --- | --- | ---: | ---: |
| [Berka / PKDD 1999](https://github.com/jlacko/berka-dataset/tree/77e9972a1ead107e5f42a91dd989d587bff055a4) | `berka/full/` — `account.asc`, `trans.asc` | 4,480 | 1,056,018 |
| [Coupon](https://www.kaggle.com/competitions/coupon-purchase-prediction/data) | `coupon/full/` — `user_list.csv`, `coupon_visit_train.csv` | 12,978 | 2,159,752 |
| [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | `online_retail/full/online_retail_II.xlsx` | 417 | 18,284 |
| [Sparkov](https://www.kaggle.com/datasets/kartik2112/fraud-detection) | `sparkov/full/` — `fraudTrain.csv`, `fraudTest.csv` | 908 | 173,787 |

The pipeline checks SHA-256 hashes for the seven source files and the eight
derived tables against [the run manifest](setup/contract_hashes.json).
`build_contract.py` retains all entities with 21–800 events. Sparkov uses
90 days beginning on 2019-01-02. Online Retail groups rows by customer and
invoice. Timestamps are stored as fractional days. There is no 500-entity cap.

### Stages and resource use

The complete experiment is expensive. The reference machines used NVIDIA RTX
PRO 6000 Blackwell GPUs. Coupon alone can take days per REaLTabFormer seed.
The runner processes GPU jobs serially. `--workers` controls CPU diagnostics
and utility only. Start with a smaller run to check the installation:

```bash
python reproduce.py data
CUDA_VISIBLE_DEVICES=0 python run_expanded.py generate --dataset online_retail --model tabularargn
python run_expanded.py evaluate --dataset online_retail --model tabularargn
OMP_NUM_THREADS=1 python eval/utility.py --dataset online_retail --model tabularargn --output results/example
```

The following stages can also be run separately after installing the environments:

| Command | Result |
| --- | --- |
| `python reproduce.py data` | Verify source files and build `data/<dataset>/raw/` |
| `python reproduce.py generation` | Generate 168 main, 48 membership inference and 72 temporal variant samples |
| `python reproduce.py evaluation --workers 4 --check` | Score generated samples and write benchmark tables |
| `python reproduce.py tables --check` | Rebuild tables from actual run summaries without fitting |
| `python figures/paper.py` | Regenerate the Sparkov and cohort plots in `results/figures/` with optional Matplotlib |

Use `python reproduce.py all --resume --check` after an interruption with
unchanged code, inputs and settings. The runner reuses checkpoints, completion
markers and cached main metrics. Use a new checkout for a different run.
The earlier `main.py` and `run.py` are legacy adapter interfaces and are not
the entry points for the paper experiment.

### Experimental protocol

The training seed is 9 and the generation seeds are 1, 2 and 3. The parent
table is fixed. TabularARGN, ClavaDDPM and REaLTabFormer use generated counts.
RCTGAN, RDBDiff, RelDiff and RGCLD use observed counts. For each dataset,
scaffolds are shared across generators within each regime. Coupon REaLTabFormer
Base seed 3 uses two interleaved customer partitions as in the experiment.

- **Fidelity:** `results/tables/3_fidelity.csv` contains the mean and sample
  standard deviation by dataset, generator and arm. Table 4 breaks down the
  components. Only the three datasets with categorical events contribute to
  the transition term.
- **Cohorts:** Table 5 compares the three generated-count models with their
  shared scaffold. The calendar plot averages the injected profiles across
  all seven models. Berka has no hourly profile.
- **Temporal comparison:** Table 6 compares the native generators with
  LGCP, IPP and homogeneous Poisson placement at the real event counts.
- **Privacy:** Table 7 uses entity-level membership AUC. Membership is split
  before model fitting. The distance attack uses a sampled reference set.
- **Utility:** Table 8 reports the downstream tasks below. `results/final_utility/`
  contains the individual scores and their summaries.

| Dataset | Prediction target | Horizon | Metric |
| --- | --- | --- | --- |
| Berka | Transaction count increases relative to the preceding week | 7 days | AP |
| Coupon | Time to the next visit, capped at the horizon | 28 days | RMSLE |
| Online Retail | Positive-value invoice count decreases relative to the preceding period | 28 days | AP |
| Sparkov | Total spending in each six-hour time band | 28 days | RMSLE |

Each predictor uses a 28-day history. Training origins advance weekly and
their outcome windows end by the test origin. The real test period ends before
the last partial day. The generators saw the full real tables, including the
evaluation period. The utility scores measure transfer to real examples.
Berka and Online Retail targets were selected after comparing candidate tasks
on the evaluation period.

### Verification boundary

The archived generated tables were re-evaluated to check the reported metrics.
The Online Retail TabularARGN pair was also trained and sampled from scratch
and the Online Retail RCTGAN pair was sampled from saved checkpoints.
Full retraining of every model has not been independently repeated for this
release. GPU kernels, runtime versions and sampling can affect new runs.
