# fasta2embeddings

Convert a fasta/fastq file into embeddings with [Evo 2](https://github.com/ArcInstitute/evo2), a genomic language model. Nextflow pipeline, runs on Slurm with GPUs.

- Input is one fasta or fastq file, can be gzipped.
- Large files are split into chunks, and each chunk is its own GPU job.
- Embeddings are saved as [safetensors](https://github.com/huggingface/safetensors), ready for PyTorch.

## Workflow

```mermaid
flowchart LR
    seq[/fasta or fastq/] --> split["<b>Split</b><br/>into chunks"]
    split --> embed["<b>Embed</b><br/>Evo 2, on GPU"]
    embed --> out[/safetensors/]
    embed -. optional .-> pool["<b>Pool</b><br/>mean over positions"]
```

## Usage

```shell
# With Nextflow
nextflow run artorias111/fasta2embeddings --sequence /path/to/sequence.fasta -c /custom/config

# run with aliasing on Illinois Campus Cluster
embeddings --sequence /path/to/sequence.fa
```

The pipeline expects the following in your environment (can be `conda` or `venv`):
- Evo 2 (CUDA 12.8): https://github.com/ArcInstitute/evo2
- EasyEvo2: https://github.com/ylab-hi/EasyEvo2

## Config

`nextflow.config` contains sensible defaults. You need to provide a custom config for your specific HPC/local computer. See `taiga_evo7b.config` for an example. Pass it with `-c` in your `nextflow run` command, and it's added on top of the default `nextflow.config`.

| Param | Default | Meaning |
|---|---|---|
| `sequence` | | input fasta/fastq |
| `chunksize` | `50000` | sequences per chunk |
| `pool` | `false` | run the pooling step |
| `pool_skip` | `10` | positions to leave out when pooling |

## Output

| Path | Contents |
|---|---|
| `*.safetensors/` | embeddings, one file per chunk, and `safetensor.dimension_check.txt` |
| `work/` | intermediate files and a copy of the output. You can safely remove this once you have all your safetensors |

To look at the embeddings in Python:

```python
from safetensors import safe_open

with safe_open("chunk.safetensors", framework="pt") as f:
    for key in f.keys():
        print(key, f.get_tensor(key).shape)
```

A word of caution: the embeddings are the same length as the sequence (the exact dimensions can differ based on the Evo 2 model you're using), see EasyEvo2's documentation. If your sequences are of different lengths, your embeddings will also reflect the same. That's not ideal for most downstream analyses without filtering. On the flipside, an ideal case to use without filtering would be to generate embeddings for _k_-mers.

## Pooling (Haven't tested it yet)
`bin/pool_embeddings.py` turns the per-position output into one fixed-length vector per sequence, by taking the mean over positions. This overcomes the length issue if needed. 

By default it leaves out the first 10 positions. At layer 26 of Evo 2 7B, those first positions have norms 7-50x larger than the rest and would dominate the mean. Change this with `--skip`.

```shell
python bin/pool_embeddings.py --safetensor out/*.safetensors --output pooled.safetensors
```

## License

MIT, see `LICENSE`.
