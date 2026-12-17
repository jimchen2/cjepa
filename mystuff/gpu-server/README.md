# Access a university server through a reverse SSH tunnel

This guide lets you connect from another machine to a university server that normally accepts SSH only from the university network. A public VPS (such as a small Linode) acts as the intermediary. You do **not** need sudo on the university server.

**Before you start:** Check university policy and obtain any required approval. A reverse tunnel can bypass the network restrictions protecting the server. Don't use this setup if it is prohibited.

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

First, log in to the university server as usual. From its terminal, run:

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
