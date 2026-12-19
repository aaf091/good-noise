# Deploying Silsila

## What the service needs

| | requirement | why |
|---|---|---|
| GPU | any CUDA card, **≥8 GB** | the attack is GPU-bound; on CPU a clip takes minutes instead of seconds |
| ffmpeg | system package | MP3 / M4A / Opus decode. Without it those uploads fail at load |
| disk | ~1 GB models + audio working set | audio is deleted after 48 h |
| RAM | 8 GB | audio is held as float32 during processing |

**GPU sizing.** Memory cost is ~37 MB per audio-second, measured. The service
sizes chunks to ~55 % of free VRAM (floor 60 s, ceiling 420 s), so it will not
OOM on a small card — it just processes in smaller pieces and takes longer.

| GPU | chunk size | notes |
|---|---|---|
| RTX 5090 (24 GB) | ~354 s | dev box |
| **T4 (16 GB) — AWS G4** | **~214 s** | the target in the brief; fits fine |
| 8 GB | ~107 s | works, slower |

## Run it

```bash
docker build -f silsila/Dockerfile -t silsila .
docker run --gpus all -p 8000:8000 silsila
# http://localhost:8000
```

Without Docker:

```bash
pip install -r silsila/requirements.txt      # torch matching your CUDA first
apt-get install -y ffmpeg
python silsila/server.py
```

Check it is alive — `ready` must be `true` before uploads will be accepted:

```bash
curl localhost:8000/api/health
# {"ready":true,"device":"cuda","gpu":"Tesla T4","queued":0}
```

## Split deploy: frontend on Vercel, backend on Modal

The page in `silsila/static/` is plain static HTML, so it can be served from
Vercel without waking a GPU. The backend (model, job queue, audio) stays on
Modal's T4. The page calls the backend directly; CORS is already open in
`server.py`.

1. Deploy the backend and note the URL it prints:

   ```bash
   modal deploy modal_app.py
   # => https://<workspace>--silsila-serve.modal.run
   ```

2. Put that URL in `silsila/static/config.js`, with no trailing slash:

   ```js
   window.SILSILA_API_BASE = "https://<workspace>--silsila-serve.modal.run";
   ```

3. Deploy the static folder to Vercel. Either import the repo in the Vercel
   dashboard with **Root Directory** set to `silsila/static` (framework preset
   "Other", no build command), or from the CLI:

   ```bash
   cd silsila/static && npx vercel --prod
   ```

Opening the page calls `/api/health` on Modal, which starts the GPU container
while the user picks a file. The page shows "waking the server…" during the
container cold start and "engine warming up…" while the model loads; uploads
are accepted once it reports ready.

Leave `SILSILA_API_BASE` empty to serve the page from the backend itself
(local `python silsila/server.py`, or the Modal URL's own `/`).

## Operational notes

**One job at a time.** The queue is single-consumer by design: the GPU model is
loaded once per process and concurrent jobs would race for the same device. To
scale, run more containers behind a load balancer rather than more workers in
one container — each worker would load its own copy of the model into VRAM.

**Cold start** is ~5 s (model load). The Dockerfile bakes the encoder into the
image so a fresh container does not additionally wait on a HuggingFace download.

**Audio retention.** Uploads and outputs live in `WORK_DIR`
(`$TMPDIR/silsila_jobs`) and are deleted after 48 h by a sweeper that runs every
10 minutes. The sweep also removes orphaned directories from previous processes,
so a crash or redeploy cannot leave audio behind indefinitely. The ledger keeps
hashes, parameters and metrics — **never audio**.

**Job durability.** Finished jobs persist a small JSON record beside their audio
and are restored on boot, so a redeploy does not 404 a user's download link.
Anything caught mid-flight by a restart is marked failed rather than left
polling forever.

**Ledger.** `experiments/silsila_ledger.jsonl`, one strict-JSON receipt per line.
Mount it on a volume — in the container it is ephemeral. For production, write
it to a database instead; the receipt dict is already flat and JSON-safe.

## Limits to know before launch

- **16 kHz mono, voice-first.** The attacks target 16 kHz speech models, so a
  44.1 kHz stereo music mix comes back as 16 kHz mono. Correct for podcasts and
  vocal stems; a real limitation for full music, and it would need a band-split
  path to address.
- **50 MB / 15 min upload cap**, enforced server-side.
- **Protection weakens slightly with length** under chunking (−0.80 at 90 s to
  −0.62 at 600 s), though every measured value is far below the 0.25
  cloning-failure threshold. See `ROBUSTNESS.md`.
- **No authentication.** The service is open by design for the beta. Put it
  behind whatever front door you use before it is public.

## Verifying a deployment

```bash
python silsila/test_api.py          # 18 checks: formats, degenerate audio, abuse, queue
python silsila/test_robustness.py   # does protection survive MP3/AAC/resampling?
python silsila/test_speakers.py     # does it hold across different voices?
python silsila/test_longform.py     # bounded memory + no seams on long uploads
```
