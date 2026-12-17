# Connect to the GPU server

Reach the university GPU server (`eecs-s-sail2025`, account `jichen@uark.edu`) using a **double-SSH** workflow through the Linode bastion (`45.56.74.188`, account `tunnel`):

1. SSH into the Linode (`tunnel@45.56.74.188`).
2. From the Linode, run `ssh gpu`.

Because `eecs-s-sail2025` sits on a private university network, it keeps a persistent reverse SSH tunnel open to the Linode on loopback port `127.0.0.1:2222`. The Linode holds a dedicated passwordless key (`~/.ssh/id_ed25519_gpu`), pins the GPU server's host key, and defines the `gpu` SSH alias—so the second hop requires no GPU key on your laptop, no password, and no host-key prompt.

> **Security note:** Because `tunnel@45.56.74.188` holds a passwordless SSH key for `jichen@uark.edu@eecs-s-sail2025`, anyone who can log into `tunnel@45.56.74.188` can enter the GPU server directly. Never store the `tunnel` password or any private keys in this repository. Rotate the `tunnel` password if it is ever exposed, or switch Linode `sshd` to key-only authentication (see [Optional Linode hardening](#optional-linode-hardening)).

## Connect

### Interactive (two steps)

```bash
ssh tunnel@45.56.74.188
```

Once on the Linode:

```bash
ssh gpu
```

### Interactive (one-liner)

```bash
ssh -t tunnel@45.56.74.188 ssh gpu
```

### Run a single command without an interactive shell

```bash
ssh tunnel@45.56.74.188 'ssh gpu "hostname; whoami"'
```

Expected output:

```text
eecs-s-sail2025
jichen@uark.edu
```

On the Linode, `~/.ssh/config` defines `Host gpu` as:

```sshconfig
Host gpu
    HostName 127.0.0.1
    Port 2222
    User jichen@uark.edu
    IdentityFile ~/.ssh/id_ed25519_gpu
    IdentitiesOnly yes
    PasswordAuthentication no
    KbdInteractiveAuthentication no
    StrictHostKeyChecking yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

## Keys and host-key fingerprints

Each hop uses a separate ED25519 key so either side can be revoked independently without affecting the other.

| Purpose | Private key location | Comment / ED25519 fingerprint | Where `.pub` is authorized | Restrictions |
|---|---|---|---|---|
| Linode → GPU login (`ssh gpu`) | Linode: `~/.ssh/id_ed25519_gpu` | `linode-to-gpu`<br>`SHA256:FBVmePxuBgymjvLvrzsEk8+WWTee2NE67oQru9Py8OE` | GPU: `~/.ssh/authorized_keys` | `from="127.0.0.1,::1"` (only accepted over the local reverse tunnel) |
| GPU → Linode reverse tunnel | GPU: `~/.ssh/id_ed25519_gpu_tunnel` | `gpu-reverse-tunnel`<br>`SHA256:UxcSf7cuFuwlnOFHoxKd2fwJEXA20bKTNZlPdtn1DaE` | Linode: `~/.ssh/authorized_keys` | `restrict,command="/bin/false",port-forwarding,permitlisten="127.0.0.1:2222",permitopen="127.0.0.1:1"` (no shell, only loopback port `2222`) |

Expected SSH host keys (ED25519):

- **Linode (`45.56.74.188`):** `SHA256:96xltbauZVCJdG8HGVvQMEyVyD34fKhqywpGbjv9oHE`
- **GPU (`eecs-s-sail2025`, pinned on Linode as `[127.0.0.1]:2222`):** `SHA256:OTYsO8iNCYKfElf8B9xGj6LxLFZbBfdyRZb9mpCi83Q`

On a new laptop/client, verify the Linode host-key fingerprint above before accepting it on first login.

## How the reverse tunnel stays up (GPU side)

The GPU initiates and maintains the reverse tunnel automatically using `~/.local/bin/ensure-gpu-tunnel.sh`, scheduled via `jichen@uark.edu`'s `crontab`:

```cron
@reboot /home/jichen/.local/bin/ensure-gpu-tunnel.sh
* * * * * /home/jichen/.local/bin/ensure-gpu-tunnel.sh
```

What the script does:

- Acquires a non-blocking lock (`/tmp/gpu-reverse-tunnel-<uid>.lock`) via `flock` and checks whether a tunnel `ssh` process for `127.0.0.1:2222:localhost:22` to `tunnel@45.56.74.188` is already running. If so, it exits immediately without spawning a duplicate.
- Otherwise, starts `ssh -fN` with `~/.ssh/id_ed25519_gpu_tunnel`, `IdentitiesOnly=yes`, `BatchMode=yes`, `StrictHostKeyChecking=yes`, `ExitOnForwardFailure=yes`, `ServerAliveInterval=30`, `ServerAliveCountMax=3`, and `-R 127.0.0.1:2222:localhost:22`.
- Logs start attempts and errors to `/tmp/gpu-reverse-tunnel-<uid>.log` (kept trimmed to the last 100 lines once it exceeds 200 lines).

The listener stays bound to the Linode's loopback interface (`127.0.0.1:2222`); do not expose port `2222` publicly, and do not start a second tunnel manually alongside a running one.

## Tunnel recovery and maintenance

Only run these on `eecs-s-sail2025` (connect via the university network or VPN if the tunnel is down):

```bash
# Check whether the tunnel process is running
ps -ww -u "$(id -u)" -o pid,etime,args= | grep -E '(/usr/bin/)?ssh ' | grep 45.56.74.188

# Inspect the recent launch log
cat "/tmp/gpu-reverse-tunnel-$(id -u).log"

# Trigger the watchdog immediately (otherwise cron checks every minute)
~/.local/bin/ensure-gpu-tunnel.sh
```

To run the tunnel manually in the foreground for debugging (stop with `Ctrl+C`):

```bash
ssh -N \
  -i ~/.ssh/id_ed25519_gpu_tunnel \
  -o IdentitiesOnly=yes \
  -o BatchMode=yes \
  -o StrictHostKeyChecking=yes \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:2222:localhost:22 \
  tunnel@45.56.74.188
```

To pause or stop the tunnel permanently, disable or remove the `ensure-gpu-tunnel.sh` lines in `crontab -e` first, then kill the running `ssh -fN` PID (otherwise cron will restart it within a minute).

## Optional Linode hardening

Run as `root` on the Linode if you want to tighten security and stale-socket recovery:

1. **Rotate the `tunnel` password:** `passwd tunnel` (or append a dedicated client public key to `/home/tunnel/.ssh/authorized_keys` and disable password login with `PasswordAuthentication no` in `/etc/ssh/sshd_config`).
2. **Clear stale port `2222` bindings faster after abrupt disconnects:** add `ClientAliveInterval 30` and `ClientAliveCountMax 3` to `/etc/ssh/sshd_config`, test with `sshd -t`, and reload `sshd`.

## Revocation and troubleshooting

- **Revoke Linode's access to the GPU:** remove the `linode-to-gpu` line from `~/.ssh/authorized_keys` on `eecs-s-sail2025` (you can still log into `eecs-s-sail2025` directly over the university network/VPN using your university password).
- **Revoke the GPU's tunnel key:** remove the `gpu-reverse-tunnel` line from `~/.ssh/authorized_keys` on the Linode.
- **`Connection refused` when running `ssh gpu`:** on the Linode, run `ss -tln | grep 2222`. If nothing is listening, wait ~1–2 minutes for cron recovery or inspect the tunnel process and log on the GPU via university VPN.
- **`ssh gpu` fails authentication:** verify permissions on the Linode (`~/.ssh` is `700`, `id_ed25519_gpu`, `config`, and `known_hosts` are `600`) and confirm `linode-to-gpu` with `from="127.0.0.1,::1"` is still in `~/.ssh/authorized_keys` on the GPU.
- **Host-key warning:** stop and compare the presented fingerprint against the expected ED25519 fingerprints above before proceeding. Never blindly accept a changed host key.
- **Port-forward setup fails on the GPU:** port `2222` is already bound on the Linode—either the healthy tunnel is already running or a stale `sshd` socket has not timed out yet.
