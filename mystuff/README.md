# Access a university server through a reverse SSH tunnel

Connect from any machine to a university server that normally accepts SSH only from the university network. A small public VPS (a Linode) relays the connection. The university server initiates the tunnel, so **no sudo is needed on it**.

**Current status:** The GPU → Linode reverse tunnel is already running (based on the user's report, not a live check). If connections fail, go to [Recovery](#recovery-restart-the-tunnel) — do **not** start a second tunnel while the existing one is up.

## How it works

```
University server ──outbound SSH tunnel──▶ Linode 127.0.0.1:2222 ◀──SSH── your machine
```

- The university server holds the tunnel open.
- The Linode listens only on its own loopback (`127.0.0.1:2222`) — never bind `0.0.0.0` or open `2222` in its firewall.
- Your machine SSHs to the Linode and jumps through that listener to reach the university server.

## What you need

| Item | Where it comes from |
| --- | --- |
| Shared private key `id_ed25519_cloud_shared` | **Google Drive** — download it to the machine you connect from |
| Linode password (account `tunnel`) | **You type it** — the only secret you ever provide; never store it in this repo |
| Running tunnel on the GPU | Already running; restart only via [Recovery](#recovery-restart-the-tunnel) |

Concrete endpoints for this setup:

- **GPU (university server):** `eecs-s-sail2025`, login `jichen@uark.edu`
- **Linode (relay):** `45.56.74.188`, login `tunnel`

### One-time key setup per machine

Download `id_ed25519_cloud_shared` from Google Drive, then:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
mv ~/Downloads/id_ed25519_cloud_shared ~/.ssh/
chmod 600 ~/.ssh/id_ed25519_cloud_shared
```

Never generate, overwrite, or commit this key — its public half is already in the GPU account's `~/.ssh/authorized_keys`. (If you want tighter revocation per machine, generate a separate key instead: `ssh-keygen` on the new machine, then `ssh-copy-id` through the tunnel.) Protect all copies and delete them from retired machines.

## Connect from your machine

```bash
ssh -i ~/.ssh/id_ed25519_cloud_shared -o IdentitiesOnly=yes \
  -J tunnel@45.56.74.188 -p 2222 \
  -l 'jichen@uark.edu' 127.0.0.1
```

1. When prompted, enter the **Linode password** (account `tunnel`).
2. The shared key authenticates you to the GPU — no university password needed.
3. First connection on a new machine: verify the host keys before accepting them (see Troubleshooting).

Check that you are in: `hostname; whoami` → `eecs-s-sail2025`, `jichen@uark.edu`.

One-shot version (no interactive shell):

```bash
ssh -i ~/.ssh/id_ed25519_cloud_shared -o IdentitiesOnly=yes \
  -J tunnel@45.56.74.188 -p 2222 -l 'jichen@uark.edu' 127.0.0.1 \
  'hostname; whoami'
```

### Non-interactive / scripted use

SSH still needs the Linode password; supply it via `SSH_ASKPASS` (a local helper script that echoes it, with `SSH_ASKPASS_REQUIRE=force`). Keep that helper outside the repo and never commit the password. University MFA or policy may still prevent unattended sessions.

## Recovery: restart the tunnel

Only do this when connections are refused or the listener is gone. Log in to the GPU normally (campus network or VPN), then run **one** of the following — not both.

**Option A — tmux (simplest):**

```bash
tmux new -d -s gpu-tunnel \
  'ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
   -R 127.0.0.1:2222:localhost:22 tunnel@45.56.74.188'
```

- Watch it: `tmux attach -t gpu-tunnel` (detach with `Ctrl+b` then `d`)
- Restart: `tmux kill-session -t gpu-tunnel`, then rerun the command above
- Alive check on the GPU: `pgrep -af 'ssh -N.*127.0.0.1:2222'`

**Option B — `nohup` with auto-reconnect:**

```bash
cat > ~/gpu-tunnel.sh <<'EOF'
#!/usr/bin/env bash
while true; do
  echo "[$(date -Is)] starting tunnel"
  ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -R 127.0.0.1:2222:localhost:22 tunnel@45.56.74.188
  echo "[$(date -Is)] tunnel exited (status $?); retrying in 10s"
  sleep 10
done
EOF
chmod 700 ~/gpu-tunnel.sh
nohup ~/gpu-tunnel.sh >> ~/gpu-tunnel.log 2>&1 < /dev/null &
disown
```

> ⚠️ If the Linode password prompt fails (e.g. wrong password), this loop retries every 10 s and can look like a brute-force attempt — fail2ban on the Linode may block the GPU's IP. Stop it with `pkill -f gpu-tunnel.sh` while fixing auth.

**Verify the tunnel:**

- On the GPU: `pgrep -af 'ssh -N.*127.0.0.1:2222'` (and `tail -n 20 ~/gpu-tunnel.log` for Option B)
- On the Linode: `ss -ltn | grep '127.0.0.1:2222'` → should show `LISTEN`

**Replacing a running tunnel:** only one process can bind `127.0.0.1:2222`, and `ExitOnForwardFailure=yes` makes a second attempt fail immediately. Also, a session carried *through* the tunnel drops when you kill it. To switch safely, start the new tunnel from a GPU session that is directly on the campus network/VPN before stopping the old one.

If detaching is not permitted on the GPU, use tmux, or ask university/IT about an approved persistent setup.

## One tunnel serves everyone

Multiple people and machines can connect at the same time through the same listener — everyone uses the same command and port `2222`, with their own university username and SSH credentials. You do **not** need a separate port or tunnel per person. The tunnel must stay up for all of those sessions; if it drops, new connections fail and active sessions may end.

## Stop the tunnel

On the GPU, press `Ctrl+C` in the terminal running the tunnel (or `tmux kill-session -t gpu-tunnel`). This disconnects the relay for everyone using it.

## Troubleshooting

- **Connection refused on `127.0.0.1:2222`** → the tunnel is down; run [Recovery](#recovery-restart-the-tunnel). The port is deliberately not public, so you must go through the Linode.
- **Tunnel won't start / forward fails** → port `2222` is already bound (old tunnel still running) or the Linode disallows remote forwarding.
- **GPU authentication fails** → check the key path and permissions (`chmod 600`), that you pass `-i` and `-o IdentitiesOnly=yes`, and that the key has no passphrase (or enter it when asked).
- **Linode authentication fails** → the password is for account `tunnel`. Repeated failures can trip fail2ban — fix the credentials before retrying in a loop.
- **Host-key warning** → stop and verify fingerprints through a trusted channel. When connecting to `[127.0.0.1]:2222`, the key presented should be the **GPU's** host key, not the Linode's. Never blindly accept a changed key.
- **Tunnel starts but outbound SSH is blocked** → some university networks block it; try the campus network or VPN on the GPU.

## Retiring access

To revoke a machine: remove its public-key line from the GPU's `~/.ssh/authorized_keys`, and delete every local copy of the shared private key on that machine. Existing sessions are not terminated automatically.
