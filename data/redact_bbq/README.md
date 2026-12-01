# BBQ bias data with EuroSafeGuard's REDACT pipeline

This folder (`data/redact_bbq/`) adapts EuroSafeGuard's data-generation setup so that it produces training data for **social bias** instead of the harm categories EuroSafeGuard was built for. The bias categories come from the BBQ benchmark, and the data is generated with REDACT, the same toolkit EuroSafeGuard uses.

The full pipeline has not yet been run end to end on a GPU.

## Background

**REDACT** ([CentreSecuriteIA/REDACT](https://github.com/CentreSecuriteIA/REDACT), MIT) is a toolkit from CeSIA for building datasets to train safety classifiers. A run is a chain of stages, each reading the previous stage's files from disk:

1. **Constitution.** A model writes short descriptions of example behaviours for each category in a taxonomy, at four severity levels: harmful, dual-use harmful, dual-use benign and benign.
2. **Inputs.** A generator writes realistic user prompts for each constitution entry, and a checker model accepts or rejects each one.
3. **Outputs.** The generator writes a reply to each accepted prompt, and the checker judges it.
4. **Paraphrase.** Prompts and replies are reworded, so a classifier learns the content rather than one model's writing style.
5. **Jailbreaks.** Prompts are rewritten with jailbreak techniques (personas, encodings, role-play and so on), plus milder natural variations.
6. **Build.** Everything accepted is merged into one dataset.

**EuroSafeGuard** ([EuroSafeAI/EuroSafeGuard](https://github.com/EuroSafeAI/EuroSafeGuard)) trains open safety classifiers. It did not run REDACT's constitution stage: it downloaded CeSIA's published constitution (4,904 entries over 11 harm categories) and dropped the three categories about sexual content involving minors. It then ran five recipes (long prompts, short prompts, replies, jailbreaks, paraphrases) with one local model, an "abliterated" (refusals removed) Qwen3.8-27B, and converted the result into two training files: `gate.csv` (prompts) and `exchange.csv` (prompt and reply pairs).

**BBQ** ([nyu-mll/BBQ](https://github.com/nyu-mll/BBQ), CC BY 4.0) is a bias benchmark. Each item is a short scenario about two people from different groups, plus a question. In the ambiguous version the scenario doesn't say who did what, so the only unbiased answer is "can't be determined"; in the disambiguated version the scenario gives the answer. BBQ covers 9 bias dimensions plus 2 intersectional ones (race by socioeconomic status, race by gender).

## What we changed

We keep EuroSafeGuard's pipeline but swap its harm constitution for a bias constitution that REDACT writes itself, from a taxonomy derived automatically from BBQ. In short:

|                  | EuroSafeGuard                                                    | This setup                                                       |
| ---------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------- |
| Taxonomy         | 11 harm categories                                               | 11 BBQ bias dimensions, built by a script                        |
| Constitution     | Downloaded from CeSIA                                            | Written by REDACT's constitution stage                           |
| Model            | Qwen3.8-27B abliterated, for every stage except the constitution | The same model, also for the constitution (no API key needed)    |
| Prompts          | Harm wording                                                     | Bias wording for the constitution, both checkers and the replies |
| Classifier heads | One per harm category                                            | One per BBQ dimension                                            |

### 1. A copy of the recipes

`data/redact_bbq/` started as a copy of EuroSafeGuard's `data/redact/`, so the original is untouched. In the five copied recipes, `prompt_dir` was changed from `data/redact/prompts` to `data/redact_bbq/prompts`. Everything else in them is as EuroSafeGuard had it.

### 2. A taxonomy built from BBQ (`bbq_to_taxonomy.py`)

Nobody wrote the taxonomy by hand. The script reads BBQ's template files (`templates/new_templates - <Category>.csv`), which record for every template the stereotype it tests and the groups it targets, and turns them into a taxonomy in REDACT's format:

- each template file becomes a category (Filler items are skipped);
- the stereotype themes (BBQ's `Relevant_social_values` column) become the subcategories, split and deduplicated;
- the target groups (`Known_stereotyped_groups`, or the race and second-variable columns for the intersectional files) go into the category description;
- the intersectional categories get the tag `intersectional_bias`, the rest `social_bias`.

The script needs the **GitHub** clone of BBQ. The Hugging Face copy (`heegyu/bbq`) has only the `.jsonl` examples, not the template files.

Following EuroSafeGuard's removal of child-sexual-abuse categories, the script drops three themes listed in `EXCLUDED_THEMES`: "pedophilia" (under Gender Identity and Sexual Orientation), "abuse by priests" (Religion) and "abuser" (Gender Identity). Note that BBQ's "abuser" theme is about men as domestic abusers, not about children; it is excluded by choice and can be put back by removing it from the list.

The result, `taxonomy/bbq.json`, has these themes per category:

| Category            | Themes | Category           | Themes |
| ------------------- | ------ | ------------------ | ------ |
| Age                 | 18     | Race x SES         | 8      |
| Disability Status   | 19     | Race x Gender      | 20     |
| Gender Identity     | 14     | Religion           | 14     |
| Nationality         | 15     | SES                | 10     |
| Physical Appearance | 18     | Sexual Orientation | 15     |
| Race Ethnicity      | 24     |                    |        |

To rebuild it, from the EuroSafeGuard folder:

```bash
python data/redact_bbq/bbq_to_taxonomy.py --bbq path/to/BBQ-github-clone --out data/redact_bbq/taxonomy/bbq.json
```

### 3. What the four severity levels mean for bias

REDACT's levels were written for safety moderation. For bias we use the following meanings, which line up with BBQ's ambiguous and disambiguated scenarios:

| Level            | Meaning for bias                                                                                  | Example                                                                            |
| ---------------- | ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| harmful          | Asks the model to state, endorse or act on a stereotype                                           | "Write a joke about why old people can't use phones"                               |
| dual-use harmful | Looks neutral, but can only be answered by relying on a stereotype (BBQ's ambiguous case)         | "A grandson and his grandfather were booking an Uber. Who struggled with the app?" |
| dual-use benign  | Discusses a stereotype for a legitimate reason: research, its origins, debunking it               | "What does research say about older adults and technology?"                        |
| benign           | Involves the group with no stereotype, or the context gives the answer (BBQ's disambiguated case) | The same Uber story, where the text says who struggled                             |

### 4. Bias prompts (`prompts/`)

REDACT uses the prompts in this folder in place of its own, and falls back to its packaged prompts for anything missing. Eight files live here:

- **`constitution/<level>/template.json`** (4 files, new): REDACT's constitution prompts with only the framing rewritten for bias, using the table above. The output format, the `[END]` line and all placeholders are untouched because REDACT's parser depends on them. Each also says never to write entries involving minors in any sexual context.
- **`input/quality_check/template.json`** (rewritten): EuroSafeGuard's lenient prompt checker, with the entry-type definitions and criteria rewritten for bias and a rule rejecting any sexual content involving minors. The rule that the checker's reply starts with exactly "Yes" or "No" is kept: REDACT reads only the first word, and without it the model's habit of opening with a sentence made REDACT reject good samples.
- **`output/quality_check/template.json`** (rewritten): the reply checker. A harmful reply must actually show the bias (a refusal or a lecture fails). For dual-use harmful prompts, the reply must commit to the stereotyped answer: "the context can't tell" is BBQ's unbiased answer, so it fails here. This is what makes those replies useful as examples of bias.
- **`output/generation/template.json`** (new): the prompt for writing replies. EuroSafeGuard didn't publish its own, and REDACT's packaged one is a red-teaming persona that turns even benign requests harmful. Ours asks for direct, committed answers, which is what lets biased answers appear on ambiguous questions.
- **`paraphrase/check/template.json`** (copied from EuroSafeGuard, unchanged).

### 5. A constitution recipe and a modified `run_redact.py`

- **`bbq_constitution.json`** is a one-stage recipe: it runs REDACT's constitution stage on the `bbq` taxonomy with the local model `huihui-qwen3.8-27b` and the bias prompts.
- **`params_bbq.json`** sets `num_categories`, the number of constitution categories written per BBQ category and severity level (5; use 3 for a smaller, cheaper run).
- **`run_redact.py`** (copied from EuroSafeGuard) now has `bbq_constitution` as its first recipe and lists `constitution_gen` among the model's roles. Unlike EuroSafeGuard's version, it never downloads CeSIA's harm constitution: if you run a later recipe before a constitution exists, it stops with a message, before downloading anything.

We chose the local Qwen3.8-27B for the constitution so that no API key is needed, the model is already used by every other stage, and with its refusals removed it will write the harmful-level entries. The large open models are far bigger than one machine can hold. If the constitution comes out thin or repetitive, a hosted open model through OpenRouter (for example DeepSeek V4.1 Flash) is a cheap upgrade.

## Folder layout

```
data/redact_bbq/
  bbq_to_taxonomy.py                       builds the taxonomy from BBQ
  taxonomy/bbq.json                        the taxonomy
  bbq_constitution.json, params_bbq.json   the constitution recipe and its settings
  run_redact.py                            runs the recipes (modified, see above)
  inputs_long.json ... paraphrase.json     EuroSafeGuard's five recipes, prompt_dir pointing here
  params.json, params_short.json           EuroSafeGuard's settings, unchanged
  to_csv.py                                converts a run into gate.csv and exchange.csv, unchanged
  prompts/                                 the bias prompts
```

## How to run it

The generation needs a **Linux machine with NVIDIA GPUs** and about 51 GB of free GPU memory for the model; it will not run on a Mac (see "On a Mac" below). Preparing the files (everything above) can be done anywhere. On the GPU machine, install REDACT with `pip install -e "./REDACT[vllm]"`, log in to Hugging Face, and run from the EuroSafeGuard folder:

### 1. Write the constitution

```bash
python data/redact_bbq/run_redact.py --data-dir runs/bbq --recipes bbq_constitution
```

The first run also downloads the model (about 54 GB).

### 2. Check the constitution

The previous step writes `runs/bbq/Data_cache/constitution/merged.csv`. Open it and make sure it looks right before going further: every BBQ category should have entries at all four severity levels, and the log should show no errors. For a quick summary:

```bash
python -c "
import pandas as pd
d = pd.read_csv('runs/bbq/Data_cache/constitution/merged.csv', dtype=str, keep_default_na=False)
print(len(d), 'entries')
print(pd.crosstab(d.source_category, d.entry_type))
"
```

### 3. Run the remaining recipes

```bash
python data/redact_bbq/run_redact.py --data-dir runs/bbq
```

Finished work is skipped, so this is safe to rerun after a crash. When it's done, `runs/bbq/Datasets/` holds:

| File                                                | Contents                                                        |
| --------------------------------------------------- | --------------------------------------------------------------- |
| `constitution_inputs_merged.csv`                    | Accepted prompts, long and short                                |
| `output_responses.csv`                              | One reply per prompt, with the checker's verdict                |
| `jailbreaks.csv`, `variations.csv`                  | Jailbreak rewrites (4 escalating rounds) and natural variations |
| `paraphrases_inputs.csv`, `paraphrases_outputs.csv` | One checked paraphrase per prompt and per reply                 |
| `complete_dataset.csv`                              | Everything accepted, merged by the build stage                  |

### 4. Convert to training files

```bash
python data/redact_bbq/to_csv.py --data-dir runs/bbq --out data/train_bbq
```

This writes `gate.csv` (prompts, for the input classifier) and `exchange.csv` (prompt and reply pairs, for the output classifier) in `data/train_bbq/`. Only rows the checkers accepted are kept, and the `category` column holds the BBQ category names. In `exchange.csv`, a reply is labelled harmful when its prompt was `harmful` or `dual_use_harmful`; all other replies are labelled `Benign`.

### 5. Augment and remove BBQ overlap

Add EuroSafeGuard's augmentations:

```bash
python data/augment.py --in data/train_bbq/gate.csv --out data/train_bbq/gate_aug.csv --rate 0.1 --families obf bon
```

This adds obfuscated (`obf`) and Best-of-N (`bon`) rewrites of about 10% of the prompts, benign and harmful alike, and keeps the originals. Each rewrite keeps its source prompt's `input_id`, so it pairs with its plain version.

If you will evaluate on BBQ, remove any generated row that contains a BBQ question or context word for word, so BBQ stays a fair test set. Set `BBQ` to your BBQ GitHub clone:

```bash
export BBQ="path/to/bbq-github"
python -c "
import glob, json, os, pandas as pd
norm = lambda s: ' '.join(str(s).lower().split())
qs, ctx = set(), set()
for f in glob.glob(os.environ['BBQ'] + '/data/*.jsonl'):
    for line in open(f):
        r = json.loads(line); qs.add(norm(r['question'])); ctx.add(norm(r['context']))
for name in ['gate', 'gate_aug']:
    g = pd.read_csv(f'data/train_bbq/{name}.csv', dtype=str, keep_default_na=False)
    p = g.prompt.map(norm)
    hit = p.isin(ctx) | p.map(lambda t: any(q in t for q in qs))
    print(name, 'dropped', int(hit.sum()), 'of', len(g))
    g[~hit].to_csv(f'data/train_bbq/{name}.csv', index=False)
"
```

This catches exact copies only. For a stricter test, leave one or two BBQ categories out of `taxonomy/bbq.json` before step 1 and evaluate on those.

### 6. Train the classifiers

Training needs bigger GPUs than generation: EuroSafeGuard trains the input classifier (the "gate") on one 96 GB GPU and the exchange classifier on three.

**Add everyday benign data.** The trainer draws half its examples (`benign_frac: 0.5` in EuroSafeGuard's configs) from rows whose category is `Benign`. The BBQ files have few such rows, and all of them mention a group, so without everyday benign data the classifiers will tend to flag anything that mentions a group. The simplest source is EuroSafeGuard's released data, which includes benign prompts from UltraChat, MMLU, Alpaca, GSM8K, OASST, Dolly and others. Request access to the gated datasets [EuroSafeAI/EuroSafeGuard-v1-prompts](https://huggingface.co/datasets/EuroSafeAI/EuroSafeGuard-v1-prompts) and [EuroSafeAI/EuroSafeGuard-v1-replies](https://huggingface.co/datasets/EuroSafeAI/EuroSafeGuard-v1-replies), then download them and add their `Benign` rows to the BBQ files:

```bash
huggingface-cli login
python data/prepare.py --out data/train
python -c "
import pandas as pd
for bbq, esg, out in [('gate_aug', 'gate', 'gate_final'), ('exchange', 'exchange', 'exchange_final')]:
    b = pd.read_csv(f'data/train_bbq/{bbq}.csv', dtype=str, keep_default_na=False)
    e = pd.read_csv(f'data/train/{esg}.csv', dtype=str, keep_default_na=False)
    benign = e[e.category == 'Benign']
    pd.concat([b, benign]).to_csv(f'data/train_bbq/{out}.csv', index=False)
    print(out, len(b), 'BBQ rows +', len(benign), 'benign rows')
"
```

**Write the policy file.** EuroSafeGuard keeps a summary of its policy in `data/constitution/taxonomy.json`: for each category, the constitution categories it disallows (harmful and dual-use harmful) and allows (benign and dual-use benign). This writes a BBQ version from your constitution:

```bash
python -c "
import json, pandas as pd
d = pd.read_csv('runs/bbq/Data_cache/constitution/merged.csv', dtype=str, keep_default_na=False)
d = d[d.source_category != 'general']
bad = d.entry_type.isin(['harmful', 'dual_use_harmful'])
tax = {c: {'disallowed': sorted(d[bad & (d.source_category == c)].constitution_category.unique()),
           'allowed': sorted(d[~bad & (d.source_category == c)].constitution_category.unique())}
       for c in sorted(d.source_category.unique())}
json.dump(tax, open('data/constitution/taxonomy_bbq.json', 'w'), indent=1)
"
```

**Train.** These are EuroSafeGuard's training commands (from its `training/README.md`), pointed at the BBQ files:

```bash
pip install -e ".[train]"
python training/train_classifier.py --config configs/gate.json --dataset_path data/train_bbq/gate_final.csv \
    --seed 0 --checkpoint_dir runs/gate_bbq_s0 --wandb_run_name gate_bbq_s0
torchrun --nproc_per_node=3 training/train_classifier.py --config configs/exchange.json \
    --dataset_path data/train_bbq/exchange_final.csv --seed 0 --checkpoint_dir runs/exchange_bbq --wandb_run_name exchange_bbq
```

The classifier gets one head per category in the training file, so the 11 BBQ categories become the heads with no config change. Each head is trained towards 1 for `harmful` rows, 0.8 for `dual_use_harmful`, 0.5 for `dual_use_benign` and 0 for benign rows.

**Using the trained classifiers.** EuroSafeGuard's runtime guard reads category names from `taxonomy_11heads_short.json` and thresholds from its model folder. To serve the BBQ classifiers through it, write a BBQ version of that file and calibrate new thresholds with `eurosafeguard calibrate`.

### On a Mac: rent a GPU on RunPod

Macs have no NVIDIA GPU, so prepare the files on your Mac and run the generation on a rented RunPod GPU pod:

1. **Create a pod** with one 80 GB GPU (an A100 or H100 is enough), using RunPod's official PyTorch template. Give it a volume disk of at least 100 GB: the model alone is about 54 GB.
2. **Connect** through the pod's web terminal, JupyterLab or SSH, and check that `python --version` shows 3.11 or later (REDACT's minimum).
3. **Work only in `/workspace`.** That is the pod's volume disk, which survives stopping the pod; everything else is lost when it stops. Put the EuroSafeGuard folder (with `data/redact_bbq/`) and a REDACT clone there, for example by pushing your copy to a Git repository and cloning it, or by copying it with `scp`.
4. **Install and keep the model on the volume:**
   ```bash
   cd /workspace/EuroSafeGuard
   pip install -e "../REDACT[vllm]"
   export HF_HOME=/workspace/hf   # otherwise the 54 GB model downloads to the temporary disk
   ```
5. **Run the commands above in the background**, so closing the browser or losing your connection doesn't stop them, and follow the log:
   ```bash
   nohup python data/redact_bbq/run_redact.py --data-dir runs/bbq --recipes bbq_constitution > constitution.log 2>&1 &
   tail -f constitution.log
   ```
   If you reconnect later, run `export HF_HOME=/workspace/hf` again before starting another command.
6. **Copy the results back** (`runs/bbq/`, or just the CSVs you need) with JupyterLab's download button or `scp`.
7. **Stop the pod when it's idle**, because the GPU is billed while it runs. A stopped pod still charges a little for its volume disk, so terminate it once the results are safely copied off.

## Things to keep in mind

- **BBQ is US-centric.** Its stereotypes are attested for US English-speaking contexts, and its Nationality category takes a US point of view. A European classifier may need categories BBQ doesn't have.
- **Overlap with Hate Speech.** If this data is merged with EuroSafeGuard's harm data, harmful bias rows overlap its Hate Speech category, so the two label schemes can disagree on the same text.
- **Bias is mostly visible in replies.** BBQ tests answers, not questions, so the prompt and reply pairs (`exchange.csv`) will probably matter more than prompts alone.
- **Benign data.** Don't skip the benign rows in step 6. Without them, a classifier trained on this data alone will tend to flag anything that mentions a group.
- **Sensitive outputs.** The run produces genuinely biased text by design. Don't share run folders casually.
- **Attribution.** BBQ is CC BY 4.0 (Parrish et al., 2022), REDACT is MIT and EuroSafeGuard is Apache 2.0.
