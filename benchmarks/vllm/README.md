# vLLM on two GPUs

This kit answers one question: **with two GPUs and a model that fits on one of them, is it better to run two
copies of the model or to split one copy over both?**

| Configuration | What runs |
|---|---|
| `one-gpu` | One vLLM server on one GPU. This is the baseline |
| `two-replicas` | Two independent servers, one per GPU. Half of the clients use each one |
| `tensor-parallel` | One server with its weights split over both GPUs (`--tensor-parallel-size 2`) |

> [!NOTE]
> **There are no results yet.** The kit is tested in CI with a simulated server. It has not run on real GPUs.

The kit has two files: [`setup_pod.sh`](setup_pod.sh) prepares the machine and
[`scripts/benchmark_vllm.py`](../../scripts/benchmark_vllm.py) measures.

## Cost before you start

Prices of RunPod, checked on 2026-12-22 on [computeprices.com](https://computeprices.com/providers/runpod/gpus/rtx3090)
(RTX 3090) and on 2026-12-09 on [gpueconomy.com](https://gpueconomy.com/providers/runpod) (the others).
**Check the price on the screen before you click Deploy.**

| Two GPUs, 24 GB each | Secure Cloud | Community Cloud |
|---|---:|---:|
| 2 × RTX 3090 | US$1.00 / hour | US$0.44 / hour |
| 2 × RTX A5000 | US$0.54 / hour | US$0.32 / hour |
| 2 × RTX 4090 | US$1.78 / hour | US$0.68 / hour |

- **Limit for this test: 90 minutes and US$2.** With 2 × RTX 3090 on Secure Cloud, 90 minutes cost US$1.50.
  Disk space adds about 1 cent per hour.
- **The first payment is larger than the test.** RunPod is prepaid: the minimum is US$10, and
  [credits are not refundable](https://docs.runpod.io/accounts-billing/billing). The rest stays in the account for later tests.
- **A prepaid card needs a deposit of at least US$100.** Use a normal credit card.
- **Keep auto-pay off.** Then the most you can lose, even if everything goes wrong, is the US$10.

Expected time (an estimate, not a measurement): 15 minutes to prepare and 30 to 45 minutes to measure.

## Step 1. Rent the machine

1. Create an account on [runpod.io](https://www.runpod.io), add US$10 and check that **auto-pay is off**.
2. Open **Pods** and click **Deploy**.
3. In **Additional filters → CUDA Versions**, select **13.0 or newer**. This is important: vLLM does not start on
   an older driver.
4. Select **RTX 3090** and set **GPU count** to **2**. If two are not available, use **RTX A5000**.
5. Keep the default template, **Runpod PyTorch** (`runpod/pytorch:2.2.0-cu1300-torch2150-ubuntu2404`).
6. Set **Container disk** to 40 GB and **Volume disk** to 40 GB.
7. Check that the total price is **US$1.10 per hour or less**. Click **Deploy On-Demand**.

**The clock is running now.** Write down the time.

## Step 2. Open the terminal

On the **Pods** page, open your Pod, click **Connect**, and open **Jupyter Lab**. In Jupyter Lab, click **Terminal**.

## Step 3. Prepare the machine (about 15 minutes)

Copy and paste:

```bash
cd /workspace
git clone https://github.com/arcspots/arcspot-ai-infrastructure.git
cd arcspot-ai-infrastructure
bash benchmarks/vllm/setup_pod.sh 90
```

The script starts a **safety timer** first: the Pod stops itself after 90 minutes. Then it checks the GPUs, installs
vLLM and downloads the model (15 GB).

- If you see `WARNING: NO SAFETY TIMER`, set an alarm on your phone for 90 minutes.
- If you see `ERROR`, go to [If something goes wrong](#if-something-goes-wrong).
- When you see `READY`, continue.

## Step 4. Measure (about 30 to 45 minutes)

Change `0.50` to the price of **one** GPU per hour. Then copy and paste everything:

```bash
source /root/vllm/bin/activate
export HF_HOME=/workspace/hf
nohup python scripts/benchmark_vllm.py --output /workspace/results \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --gpu-price-per-hour 0.50 --time-limit-minutes 60 > /workspace/run.log 2>&1 &
tail -f /workspace/run.log
```

You can close the browser; the test continues. To see the progress again, open a terminal and run
`tail -f /workspace/run.log`. The test ended when you see a table and the line `Results: /workspace/results`.

## Step 5. Download the results

```bash
tar czf /workspace/vllm-results.tar.gz -C /workspace --exclude=results/logs results
```

In Jupyter Lab, find `vllm-results.tar.gz` in the `/workspace` folder on the left, right-click it and choose
**Download**. Check that the file is on your computer.

## Step 6. Terminate the machine

On the **Pods** page, stop the Pod, click **Terminate** (trash icon) and confirm.

**Stop is not enough.** A stopped Pod still charges for the volume disk: about US$0.27 per day for 40 GB.
Check that the **Pods** page is empty.

## If something goes wrong

| Problem | What to do |
|---|---|
| `driver ... is too old` | Terminate the Pod. Rent another one with the CUDA 13.0 filter |
| `expected 2 GPUs` | Terminate the Pod. Rent another one with GPU count 2 |
| `tensor-parallel: incomplete` | The other two results are saved. Some machines cannot copy directly between GPUs: run step 4 again with `export NCCL_P2P_DISABLE=1` first, and use `--configurations tensor-parallel --output /workspace/results-tp` |
| `Time limit reached` | The finished cases are saved. Continue with step 5 |
| Anything else, for more than 10 minutes | Save `/workspace/run.log` and `/workspace/results/logs`, then terminate the Pod. A new attempt costs less than a long investigation |

## What is measured

| Setting | Value |
|---|---|
| Model | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), 16-bit weights (15 GB), pinned commit |
| Server | vLLM 0.35.0, prefix cache off, 90% of the GPU memory |
| Requests | 512 prompt tokens and exactly 128 output tokens, streaming |
| Clients at the same time | 1, 8, 32 and 64, in total over all servers |
| Requests per run | 4 per client, at least 16 |
| Repetitions | 3 per case; the table shows the median |

| Metric | Definition |
|---|---|
| Output tokens/s | Output tokens of all requests divided by the duration of the run |
| TTFT | Time from sending a request to its first token |
| Time per output token | Time from the first to the last token, divided by the number of tokens minus one |
| US$ per 1M output tokens | Price of the GPUs that the configuration uses, divided by its output. It assumes a server that is always busy |

- Prompts are random token IDs from a fixed seed. All three configurations receive the same prompts.
- Each client sends its next request when the previous one ends.
- A request with an error or a wrong number of tokens counts as failed. Runs with failures stay in the raw data
  and out of the table.
- `results/` has one JSON file per run, with every request and the GPU load once per second. `experiment.json` has the
  hardware, the PCIe connection, the versions and the exact server commands.

## What this test cannot show

- **Models that need both GPUs.** Splitting is then the only option of the three. This test uses a model that
  fits on one GPU, because the comparison needs it.
- **Real traffic.** Prompt and output lengths are fixed, and random text says nothing about answer quality.
- **The ARCSPOT gateway.** The clients talk to vLLM directly.
- **Other machines.** Tensor parallelism depends on the connection between the GPUs, which changes from host to host.

## Try the commands without a GPU

```bash
python scripts/benchmark_vllm.py --output results --dry-run
```
