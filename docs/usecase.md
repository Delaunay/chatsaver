# Compute cluster setup (SLURM + SSH tunnel)

An agent on your laptop uses a model served on a GPU node of a cluster you reach through
SSH (here: Mila). Two limits break the link regularly:

- SSH connections to the cluster are cut after 24h, and logging in again needs MFA,
  so the tunnel cannot reconnect without you;
- the SLURM job ends (`--time`), and the next one usually lands on another node.

chatsaver on the GPU node keeps generations and conversations on disk. The relay on the
laptop holds the agent's requests open while the tunnel is down, then picks them up where they
stopped. The agent sees a slow answer, not an error.

```text
Laptop                                    Mila login node      Compute node (SLURM job)
┌─────────────────────────────────┐  SSH  ┌──────────────┐     ┌─────────────────────────────┐
│ agent ──▶ chatsaver relay :8080 │──────▶│  jump host   │────▶│ chatsaver serve :8000       │
│           (journal + web UI)    │tunnel │  (no GPU)    │     │   └─▶ llama-server :8001    │
│           ──▶ localhost:8000    │ :8000 └──────────────┘     │ sessions on $SCRATCH        │
└─────────────────────────────────┘                            └─────────────────────────────┘
```

## On the cluster: sbatch

```bash
#!/bin/bash
#SBATCH --job-name=llama-server
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00

# chatsaver launches llama-server on 127.0.0.1:8001 and serves the OpenAI API on :8000.
# The sessions live on $SCRATCH, so the next job (on any node) still has them, and
# --resume-interrupted restarts the generations the previous job did not finish.
chatsaver serve --host 127.0.0.1 --port 8000 \
  --llm-command "llama-server -m $SCRATCH/models/qwen2.5-coder-32b-q4_k_m.gguf --host 127.0.0.1 --port {port} -ngl 99 -c 16384" \
  --sessions-dir $SCRATCH/chatsaver/sessions \
  --resume-interrupted
```

```bash
sbatch llama.sbatch
squeue -u $USER -o "%i %j %T %N"   # e.g. cn-g017
```

llama-server needs no `--api-key`: it listens on 127.0.0.1 and only chatsaver talks to it.
If you give it one anyway, chatsaver finds it in the command and uses it.

### With or without a key

`--host 127.0.0.1` keeps chatsaver reachable only from the node itself, through your SSH
tunnel. No key is needed, and nothing else on the cluster can reach it.

If chatsaver must listen on the cluster network (`--host 0.0.0.0`, for example to tunnel
through the login node only), other users of the cluster can reach it. Set a key:

```bash
export CHATSAVER_API_KEY=$(cat ~/.chatsaver_key)   # in the sbatch, before `chatsaver serve`
```

## On the laptop

### SSH

```text
Host mila
    HostName login.server.mila.quebec
    Port 2222
    User yourusername
    IdentityFile ~/.ssh/id_rsa_mila

# Reach the compute node through the login node
Host mila-compute
    HostName cn-g017          # the node of the current job: update it when the job changes
    User yourusername
    ProxyJump mila
```

Tunnel to chatsaver, and run it again whenever it drops (24h limit, MFA):

```bash
ssh -N -L 8000:localhost:8000 mila-compute
# chatsaver on --host 0.0.0.0 instead: through the login node only
ssh -N -J mila -L 8000:cn-g017:8000 yourusername@login.server.mila.quebec
```

### Relay

```bash
chatsaver relay --upstream http://localhost:8000
# chatsaver has a key: give it to the relay, agents then need no key at all
CHATSAVER_UPSTREAM_API_KEY=$(cat ~/.chatsaver_key) chatsaver relay --upstream http://localhost:8000
```

The relay listens on `localhost:8080`. Open <http://localhost:8080/> for:

- **Chat**: a chat window whose requests go through the relay;
- **Requests**: every request the agent made, with its answer, reconnections and errors,
  and *Open in chat* to continue any of them;
- **Connection**: whether chatsaver is reachable, since when, the up/down history, the
  requests waiting for the link, and the sessions chatsaver saved (while the link is up).

### The agent

```bash
export OPENAI_API_BASE=http://localhost:8080/v1
export OPENAI_API_KEY=unused     # any value, unless the relay or chatsaver needs a key (see below)
curl http://localhost:8080/v1/models
```

| chatsaver key | relay started with | agent's `OPENAI_API_KEY` |
|---|---|---|
| none | `chatsaver relay` | anything |
| `CHATSAVER_API_KEY=K` | `CHATSAVER_UPSTREAM_API_KEY=K chatsaver relay` | anything |
| `CHATSAVER_API_KEY=K` | `chatsaver relay` | `K` (passed on by the relay) |

## When the link drops

1. The tunnel dies. Requests in flight move to *waiting* (shown in the UI). The relay
   retries every few seconds and keeps the agent's connection open with keepalives.
   Meanwhile the GPU node keeps generating.
2. Log in again (MFA) and restart the tunnel.
3. The relay reconnects with the same request identity. chatsaver sends what the relay missed
   (or the whole answer if it finished meanwhile), and the agent continues. Nothing is
   generated twice.

When the **SLURM job ends**, submit a new one, update `HostName` and restart the tunnel. The
new chatsaver restarts the interrupted generations from the sessions on `$SCRATCH`, and the
relay reattaches to them.

Requests wait for up to 24h (`chatsaver relay --max-wait`). The agent's own HTTP timeout may
be shorter. If the agent gives up and resends the same request, the relay reattaches it to
the request still in progress.

What the relay cannot hide: if chatsaver has to *restart* a generation (the LLM crashed)
after the agent already received part of the answer, the agent gets an error asking it to
retry. Its retry is then served by the restarted generation.
