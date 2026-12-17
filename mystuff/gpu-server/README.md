# Connect to the GPU server

Use the existing GPU reverse tunnel to reach the university GPU server. **For a normal connection, run the SSH command below from your laptop. Do not SSH into the Linode to get a shell, and do not restart the tunnel if it is already up.** SSH uses the Linode only as a jump point; your final session goes straight to the GPU.

## Connect

This setup uses the GPU host `eecs-s-sail2025`, university login `jichen@uark.edu`, Linode jump host `45.56.74.188` (account `tunnel`), and reverse-tunnel port `2222`.

Make sure the shared private key `id_ed25519_cloud_shared` is on the machine you are connecting from (it is stored in Google Drive). Set its permissions, then connect:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
chmod 600 ~/.ssh/id_ed25519_cloud_shared
ssh -i ~/.ssh/id_ed25519_cloud_shared -o IdentitiesOnly=yes \
  -J tunnel@45.56.74.188 -p 2222 \
  -l 'jichen@uark.edu' 127.0.0.1
```

This opens the GPU session directly through the tunnel; it does not open an interactive Linode session. If SSH prompts for Linode authentication, authenticate the jump connection as configured for your machine. The shared key authenticates you to the GPU. On first use, verify host-key fingerprints through a trusted channel before accepting them. Once connected, `hostname; whoami` should report the GPU host and your university account.

To run a command without an interactive GPU shell:

```bash
ssh -i ~/.ssh/id_ed25519_cloud_shared -o IdentitiesOnly=yes \
  -J tunnel@45.56.74.188 -p 2222 \
  -l 'jichen@uark.edu' 127.0.0.1 'hostname; whoami'
```

Never commit or overwrite the private key. Keep it protected (`chmod 600`) and remove copies from machines that no longer need access. For a new machine, use a separately authorized key if you need independent revocation.

## Tunnel recovery (only if the connection fails)

The GPU initiates the reverse tunnel to the Linode. The tunnel must already be running for the laptop command to work. If connections are refused, first confirm with whoever manages the GPU that the tunnel is down; **do not create a second tunnel alongside a running one**. If it really needs recovery, access the GPU through the university network or VPN and start the existing tunnel there:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:2222:localhost:22 \
  tunnel@45.56.74.188
```

Keep that process running. It is the GPU-side tunnel process, not a command to run from the laptop. The listener is restricted to the Linode's loopback interface; do not expose port `2222` publicly. Stop the foreground tunnel with `Ctrl+C`. If it is managed by an existing `tmux` session, inspect that session rather than starting another tunnel.

## Troubleshooting

- **Connection refused:** the reverse tunnel may be down. Have the GPU-side tunnel checked; do not log into the Linode or start another tunnel as a first troubleshooting step.
- **Jump-host authentication prompt/failure:** this is authentication for SSH's tunnel transport through `tunnel@45.56.74.188`, not a request for a Linode shell. Use the credentials configured for that SSH account.
- **GPU authentication failure:** check the university username, key path, and key permissions. The tunnel only provides network access; university SSH access rules still apply.
- **Host-key warning:** stop and verify the fingerprint through a trusted channel. The host key expected for `127.0.0.1:2222` is the GPU server's, not the Linode's. Never blindly accept a changed key.
- **Port-forward setup fails on the GPU:** port `2222` may already be occupied by the current tunnel, or remote forwarding may be unavailable. Check the existing process before attempting recovery.

Only one GPU-to-Linode reverse tunnel is needed for everyone who has authorized GPU SSH access. Keep private keys private and revoke retired or compromised keys from the GPU account's `~/.ssh/authorized_keys`.
