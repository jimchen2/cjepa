# Access a university server through a reverse SSH tunnel

This guide lets you connect from another machine to a university server that normally accepts SSH only from the university network. A public VPS (such as a small Linode) acts as the intermediary. You do **not** need sudo on the university server.

**Before you start:** Check university policy and obtain any required approval. A reverse tunnel can bypass the network restrictions protecting the server. Don't use this setup if it is prohibited.

**Current setup:** The GPU-to-Linode reverse tunnel is already running. To connect, go directly to [Connect from the laptop](#2-connect-from-the-laptop), or [set up a new trusted temporary server](#3-set-up-a-new-trusted-temporary-server). The tunnel setup instructions below are for recovery or reference; do not start a second tunnel while the existing one is running. This status is based on the user's report, not a live check.

## How it works

```text
University server  --outbound SSH tunnel-->  VPS  <--SSH--  Your remote machine
                     VPS localhost:2222
```

The university server opens the tunnel. The VPS listens on its own loopback interface (`127.0.0.1`), not on its public interface. Your remote machine SSHs into the VPS and uses that connection to reach the university server.

## What you need

- SSH access to the university server from the university network.
- A running VPS with a public IP and SSH access, such as a Linode.
- Permission and network access for the university server to make an outbound SSH connection to the VPS.
- SSH credentials for both the VPS and university server. The remote machine must be able to authenticate to both. A tunnel does not bypass university SSH authentication or MFA.
- The VPS SSH server must allow remote port forwarding; the university server must have an SSH service reachable on `localhost:22` (adjust the port if necessary).

Replace these placeholders in the commands below:

- `VPS_USER`: your VPS SSH username.
- `VPS_IP`: your VPS public IP address or hostname.
- `UNIVERSITY_USER`: your username on the university server.

## 1. Start the tunnel on the university server

Skip this step when the existing tunnel is running. If it needs to be restored, log in to the university server as usual. From its terminal, run:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:2222:localhost:22 \
  VPS_USER@VPS_IP
```

Authenticate to the VPS when prompted. If successful, the command normally prints nothing and stays running. Keep the session open: closing it or losing the connection stops the tunnel. `ExitOnForwardFailure` makes SSH report a failure if it cannot establish the requested port forward.

## 2. Test from the VPS

In a separate terminal, SSH into the VPS:

```bash
ssh VPS_USER@VPS_IP
```

Then, **on the VPS**, connect through the tunnel:

```bash
ssh -p 2222 UNIVERSITY_USER@127.0.0.1
```

Enter your university credentials if prompted. You should land on the university server. Check with:

```bash
hostname
whoami
```

Type `exit` to leave the university server, and `exit` again to leave the VPS.

SSH may ask you to verify a host key the first time you connect. Verify fingerprints through a trusted channel before accepting them. When connecting to `127.0.0.1:2222` from the VPS, the key presented should be the university server's SSH host key, not the VPS's.

## 3. Connect from a remote machine

From your laptop or another trusted server with an OpenSSH client, use the VPS as a jump host:

```bash
ssh -J VPS_USER@VPS_IP -p 2222 UNIVERSITY_USER@127.0.0.1
```

Here `127.0.0.1:2222` is reached **from the VPS** through the jump connection. Authenticate to the VPS and then the university server as requested. Your university SSH private key can remain on the remote client; it does not need to be copied onto the VPS.

To execute a command without opening an interactive session:

```bash
ssh -J VPS_USER@VPS_IP -p 2222 UNIVERSITY_USER@127.0.0.1 \
  'hostname; whoami'
```

For unattended jobs, configure appropriately restricted SSH keys on the client and follow your university's rules. MFA or other policy may prevent unattended authentication. Don't copy your university password or private key onto an untrusted machine, and don't expose an unauthenticated command-execution API.

## Example: connect a laptop or temporary server using a shared GPU key

This example matches the setup tested with the university GPU server and a Linode. Use it only with university approval and from machines you trust. The names below distinguish **where each command runs**:

- **GPU:** university server (`eecs-s-sail2025`), university login `jichen@uark.edu`.
- **Linode:** intermediary at `45.56.74.188`, login `tunnel`.
- **Laptop/Temp connect server:** machine you are connecting **from**. Each such machine needs access to a GPU login credential; the key on the laptop is not automatically available on a new server.

The existing setup has a key pair on the GPU named `~/.ssh/id_ed25519_cloud_shared` and `.pub`. Its public key is in the GPU account's `~/.ssh/authorized_keys`. Do not generate or overwrite it again. Its **private key** has also been copied to the laptop. Never share the private key in chat or put it in a repository.

### 1. Keep the reverse tunnel running on the GPU (recovery only)

The tunnel is already running; skip to [step 2](#2-connect-from-the-laptop) to connect. On the **GPU**, use this only if the existing tunnel is no longer running:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:2222:localhost:22 \
  tunnel@45.56.74.188
```

Enter the Linode password. Normally there is no output. A foreground command like this stops when the GPU session that started it closes, so for normal use run it detached as described in [step 1a](#1a-keep-the-tunnel-running-in-the-background-on-the-gpu).

### 1a. Keep the tunnel running in the background on the GPU

Only the **GPU -> Linode tunnel** needs to be a long-lived background process. The Linode just needs to stay powered on with `sshd` running, and the laptop only needs to run its SSH client while it is actually connected. Closing the laptop session does not stop a detached tunnel on the GPU.

**One-time setup: let the GPU log in to the Linode without a password.** A background `ssh` cannot prompt for the Linode password. On the **GPU**, create a new key for this purpose (do not overwrite `id_ed25519_cloud_shared`):

```bash
ssh-keygen -t ed25519 -N '' \
  -f ~/.ssh/id_ed25519_linode_tunnel \
  -C 'gpu-tunnel-to-linode'
cat ~/.ssh/id_ed25519_linode_tunnel.pub
```

Then, on the **Linode** (log in as `tunnel@45.56.74.188` from wherever you can), append that public-key line to the `tunnel` account's `~/.ssh/authorized_keys`:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
printf '%s\n' 'PASTE_PUBLIC_KEY_LINE_HERE' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

Verify from the **GPU** (should print `ok` and `tunnel` with no password prompt):

```bash
ssh -i ~/.ssh/id_ed25519_linode_tunnel -o IdentitiesOnly=yes \
  -o BatchMode=yes tunnel@45.56.74.188 'echo ok; whoami'
```

**Option A — tmux (simplest).** On the **GPU**, with the key above already working:

```bash
tmux new -d -s gpu-tunnel \
  'ssh -N -i ~/.ssh/id_ed25519_linode_tunnel -o IdentitiesOnly=yes -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -R 127.0.0.1:2222:localhost:22 tunnel@45.56.74.188'
```

`-d` starts tmux detached so you do not even have to stay in the session. To watch the log or restart it later: `tmux attach -t gpu-tunnel` (detach with `Ctrl+b` then `d`), `tmux kill-session -t gpu-tunnel`, then rerun the `tmux new -d ...` line.

If key login to the Linode is not set up yet, run the `ssh -N ...` command inside an attached tmux session instead so you can type the password: `tmux new -s gpu-tunnel`, run the command, then detach with `Ctrl+b` then `d`.

To check the tmux tunnel is alive on the **GPU**:

```bash
tmux ls
pgrep -af 'ssh -N.*127.0.0.1:2222'
```

**Option B — `nohup` with auto-reconnect.** On the **GPU**:

```bash
cat > ~/gpu-tunnel.sh <<'EOF'
#!/usr/bin/env bash
# Reverse tunnel: GPU -> Linode 127.0.0.1:2222 -> GPU localhost:22
while true; do
  echo "[$(date -Is)] starting tunnel"
  ssh -N \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o BatchMode=yes \
    -o IdentitiesOnly=yes \
    -i "$HOME/.ssh/id_ed25519_linode_tunnel" \
    -R 127.0.0.1:2222:localhost:22 \
    tunnel@45.56.74.188
  echo "[$(date -Is)] tunnel exited (status $?); retrying in 10s"
  sleep 10
done
EOF
chmod 700 ~/gpu-tunnel.sh
nohup ~/gpu-tunnel.sh >> ~/gpu-tunnel.log 2>&1 < /dev/null &
disown
```

`nohup` plus `disown` keeps the loop alive after the SSH session closes, and the loop reconnects if the link drops. **Verify the key login test above first:** if authentication fails, `BatchMode=yes` makes the loop retry every 10 seconds, which can look like a brute-force attempt and get the GPU IP blocked by fail2ban on the Linode. Stop the loop (`pkill -f gpu-tunnel.sh`) while you fix the key. If `autossh` is installed on the GPU, `nohup autossh -M 0 -N -i "$HOME/.ssh/id_ed25519_linode_tunnel" -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -R 127.0.0.1:2222:localhost:22 tunnel@45.56.74.188 >> ~/gpu-tunnel.log 2>&1 < /dev/null &` is an equivalent single-command alternative.

A one-off variant of the foreground command that detaches immediately is `ssh -fN ...` (it prompts for the password first, then backgrounds). It does not auto-reconnect, so prefer Option A or B.

**Verify the background tunnel:**

On the **GPU**:

```bash
pgrep -af 'ssh -N.*127.0.0.1:2222'
tail -n 20 ~/gpu-tunnel.log        # Option B
```

On the **Linode**:

```bash
ssh tunnel@45.56.74.188
ss -ltn | grep '127.0.0.1:2222'    # should show LISTEN
```

Then reconnect from the laptop with the step 2 command.

**Be careful when replacing an existing tunnel.** Only one process can bind `127.0.0.1:2222` on the Linode, and `ExitOnForwardFailure=yes` makes a second tunnel fail immediately while the old one is running. Also, if you are currently typing in a GPU session that is carried *through* the tunnel, killing the old tunnel disconnects that session. To switch from a foreground tunnel to a background one safely, either start the background tunnel from a GPU session that is directly on the campus network/VPN, or schedule it before killing the old one:

```bash
# On the GPU, while the old tunnel is still up:
nohup bash -c 'sleep 10; exec ~/gpu-tunnel.sh' >> ~/gpu-tunnel.log 2>&1 < /dev/null &
disown
# Now stop the old foreground tunnel (Ctrl+C in its terminal, or kill its PID).
# The session you are in may drop; the background loop binds 2222 about 10 s later.
```

If detaching is not permitted on the GPU or background processes get killed when your session ends, ask the university/IT about an approved persistent setup instead of relying on `nohup`; `tmux` is the next best option.

### 1b. The three things, at a glance

| Where | What has to stay running | How to check |
|---|---|---|
| **GPU server** | The detached reverse tunnel (tmux or `nohup` script from step 1a) | `pgrep -af 'ssh -N.*127.0.0.1:2222'` |
| **Linode** | Nothing extra to start — just powered on with `sshd`, and the tunnel's listener `127.0.0.1:2222` | `ss -ltn \| grep '127.0.0.1:2222'` |
| **Laptop** | Only your client session while you are using it | run step 2; closing it does not stop the GPU tunnel |

### 2. Connect from the laptop

On the **laptop**, where the private key has already been copied:

```bash
ssh -i ~/.ssh/id_ed25519_cloud_shared -o IdentitiesOnly=yes \
  -J tunnel@45.56.74.188 -p 2222 \
  -l 'jichen@uark.edu' 127.0.0.1
```

Enter the Linode password and, if requested, the key passphrase. The key authenticates to the GPU, so its account password should not be required. The laptop-to-Linode login and GPU login are separate authentications. The connection was successfully tested from the laptop.

### 3. Set up a new trusted temporary server

A new **Temp connect server** does not automatically have the laptop's key. The safer option is to generate a separate key on it and authorize its public key on the GPU; this lets you revoke access for that server independently. For example, on the **Temp connect server**:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_gpu -C 'temp-server-gpu-access'
ssh-copy-id -i ~/.ssh/id_ed25519_gpu.pub \
  -o 'ProxyJump=tunnel@45.56.74.188' \
  -o 'User=jichen@uark.edu' -p 2222 127.0.0.1
ssh -i ~/.ssh/id_ed25519_gpu -o IdentitiesOnly=yes \
  -J tunnel@45.56.74.188 -p 2222 \
  -l 'jichen@uark.edu' 127.0.0.1
```

Do not overwrite an existing key. The initial `ssh-copy-id` needs a working tunnel, Linode authentication, and GPU authentication (normally the GPU password). Verify host-key fingerprints through a trusted channel. Remove that server's public-key line from the GPU's `~/.ssh/authorized_keys` when retiring it.

Alternatively, the existing shared private key can be copied to a trusted Temp connect server from the GPU (or securely from the laptop), but this increases exposure. To copy it directly from the GPU, run on the **Temp connect server**, after ensuring the destination file does not exist:

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
scp -o 'ProxyJump=tunnel@45.56.74.188' \
  -o 'User=jichen@uark.edu' -P 2222 \
  '127.0.0.1:~/.ssh/id_ed25519_cloud_shared' \
  ~/.ssh/id_ed25519_cloud_shared
chmod 600 ~/.ssh/id_ed25519_cloud_shared
```

This initial copy requires Linode and GPU authentication. Afterwards use the laptop connection command above on the Temp connect server. Multiple machines can connect simultaneously through the one running tunnel. Revoking the shared key on the GPU blocks new key-based logins from **all** machines sharing it; remove its matching public-key line from `authorized_keys` and replace the key if it is compromised. Existing sessions are not automatically terminated. Protect all copies and delete them from retired machines.

## Multiple people or laptops connecting to the same university server

Only one reverse tunnel is needed for a given university server. The university server starts and keeps that tunnel open to the VPS using one loopback port (for example, `2222`), as in step 1:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:2222:localhost:22 \
  VPS_USER@VPS_IP
```

Leave this command running on the university server. It creates a listener on `127.0.0.1:2222` on the VPS and forwards connections through the tunnel to the university server's SSH service on `localhost:22`.

While that tunnel is running, **multiple people or laptops can connect at the same time**. Each person runs this from their own laptop, using their own university username and their own SSH credentials (with SSH access to the VPS):

```bash
ssh -J VPS_USER@VPS_IP -p 2222 UNIVERSITY_USER@127.0.0.1
```

All clients use the same VPS address and port `2222`; you do not need to assign a different port or start another reverse tunnel for each person. Each client gets a separate SSH login session to the university server, and university authentication/MFA still applies. The existing reverse tunnel must remain connected for any of those sessions to work. If it disconnects, new connections will fail and active sessions may drop.

The tunnel port is deliberately bound to `127.0.0.1` on the VPS, so clients reach it through SSH on the VPS rather than connecting to a publicly exposed `:2222` port. Do not change the bind address to `0.0.0.0` or open port `2222` in the VPS firewall. Use this only if the university permits this access method.

To check the listener on the VPS while the tunnel is up:

```bash
ss -ltn | grep '127.0.0.1:2222'
```

## Stop the tunnel

On the university server, return to the terminal running the tunnel and press `Ctrl+C`. This disconnects the relay for everyone using the tunnel. If the connection drops unexpectedly, rerun the command in step 1; for a longer-running setup, consider an approved process manager or reconnection tool if available without sudo.

## Troubleshooting

- **Tunnel command cannot connect:** Check the VPS IP, username, SSH port, firewall, and whether the university network permits outbound SSH. Some VPS providers use a username other than `root`.
- **Remote port forwarding fails:** Port `2222` may already be in use, or the VPS SSH server may disallow remote forwarding. Try another port consistently in all commands, or check the VPS SSH configuration.
- **Connection to `127.0.0.1:2222` is refused:** Check that the tunnel command is still running and that you are connecting through the VPS. The port is deliberately not publicly accessible.
- **University SSH authentication fails:** Check the university username, key, MFA and account policies. Test logging in normally; a tunnel is only a network path.
- **Host-key warning:** Stop and verify the host key. If you use `127.0.0.1:2222` for multiple tunnels, SSH may remember a different host key under that address. Don't blindly ignore a changed-key warning.
- **SSH service uses another port:** Change the final `22` in the `-R` argument to the university server's actual SSH port. Keep `2222` as the VPS-side port unless you also change the client commands.


The private key is in Google Drive
